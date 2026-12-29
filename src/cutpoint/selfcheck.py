"""Self-checks of a finished analysis (#1073): cheap sanity checks over ``highlights.json`` and
``events.json`` that warn when a detection silently failed (a kill feed that reads almost
nothing, kills never credited to the player, one signal or label behind most of the moments).

The checks only diagnose: they never change a score, a candidate or the ranking. A check
whose inputs an older file lacks is skipped, so an old project never fails here.

Each finding is ``{"code", "message", "hint", "files"}``. :func:`apply` records them in
``highlights.json``'s ``settings.self_checks``, logs one WARNING per finding and adds each to the
``--json`` envelope's ``warnings`` (the message followed by the hint).
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import PureWindowsPath
from typing import Any

from cutpoint import jsonout
from cutpoint.styles import style_name
from cutpoint.utils import ascii_slug, slugify, title_slug

logger = logging.getLogger(__name__)

CODES = (
    "feed_quiet",
    "feed_no_kills",
    "feed_missing",
    "kills_uncredited",
    "signal_dominates",
    "label_dominates",
)

# ---- feed_quiet / feed_missing -------------------------------------------------------------
# A kill feed shows a distinct line for about every kill and death. Measured on this project's
# real footage (distinct lines per hour of the whole footage): a feed that works reads 150 lines/h
# or more (Ready or Not 152, Rainbow Six Siege 441-574 once its region was right, War Thunder
# 760-2300); the bogus box that read 67 lines in 3 h of Siege was 22 lines/h. The lines/h are
# counted over the gameplay hours (footage without the menu frames, which show no feed), so a
# long menu does not hide a quiet feed: that stream was 31 lines/h of gameplay.
FEED_QUIET_LINES_PER_HOUR = 100  # under the 150 of the lowest working feed, with margin
# Less gameplay than this is too short for a rate to mean anything (a few kills at most).
FEED_MIN_GAMEPLAY_H = 0.5
# A source whose vision descriptions mention few kills is taken for a game without a kill feed,
# unless the HUD read this many payoff banners (eventtypes.PAYOFF_BANNERS) outside its feed
# regions. Then the game has kills and the feed region is what fails (#1491: a feed region placed away from the feed read nothing while the source's banners
# were read). Notices, score changes and announcements show in games without kills too.
FEED_KILL_GAME_MIN_EVENTS = 5

# ---- kills_uncredited ------------------------------------------------------------------------
# The feed read this many kills, or the vision model's descriptions of the moments mention a kill
# this many times, so a player who set ``player_tags`` should have had some credited. Fewer is
# plausible for a session without fights (a 3 h stream gave 338 descriptions, a few dozen of kills).
KILLS_MIN_READ = 5
FEED_KILL_TYPES = ("kill", "crash")  # OCR event types that are a kill or death row of a feed
KILLS_MIN_VLM_MENTIONS = 10
KILL_WORDS = re.compile(r"\b(?:kill(?:s|ed|ing)?|eliminat\w*|headshots?|takedowns?)\b", re.I)
KILL_TYPES = ("kill", "multikill")  # OCR event types of the feed

# ---- signal_dominates ------------------------------------------------------------------------
# The moments checked: the ``suggested_top`` best (what the default edit takes), at least
# SIGNAL_MIN_MOMENTS (fewer make "most" meaningless), else SIGNAL_DEFAULT_MOMENTS.
SIGNAL_DEFAULT_MOMENTS = 20
SIGNAL_MIN_MOMENTS = 10
# One OCR text or kind of event evidence behind more than this share of those moments
# is the ranking's main driver, not a spread of different reasons; and in at least this many.
# Keyword phrases are no reason here: a phrase said often ("oh my god") is what a talker says,
# not a failed detection.
SIGNAL_SHARE = 0.5
SIGNAL_MIN_COUNT = 4
OCR_TEXT_MIN_CHARS = 3  # shorter OCR texts are noise
# ---- label_dominates -------------------------------------------------------------------------
# One label named by a detection (an OCR or VLM one: ``banners``, ``explosions``, a VLM title) on
# more than this share of the candidates: that detection is probably firing on everything.
LABEL_SHARE = 0.15
LABEL_MIN_CANDIDATES = 40  # fewer candidates: a share says little (a short clip has 20 to 30)
# Labels that are no detection: what analysis names a moment when nothing does (``<style>-moment``,
# ``loud-moment``, ``vlm``) and the sounds of a reaction. A keyword phrase (``oh-my-god``) is
# skipped per candidate, from its own keywords.
GENERIC_LABEL = re.compile(r"(?:[\w-]+-moment|vlm)?")
REACTION_LABELS = frozenset(
    {"laughter", "laugh", "laughing", "cheering", "cheer", "scream", "screaming", "shout", "yell"}
)
# The ``label_source`` values (analyze.candidate_record) of a label a detection named: an events
# nominee's and a crash moment's; ``keyword`` and ``analysis`` name none.
DETECTION_SOURCES = frozenset({"event", "crash"})
LABEL_SOURCES = frozenset({"keyword", "analysis"}) | DETECTION_SOURCES  # all four values


def _finding(code: str, message: str, hint: str, files: Iterable[str] = ()) -> dict[str, Any]:
    return {"code": code, "message": message, "hint": hint, "files": list(files)}


def _name(path: str) -> str:
    """A source's file name, from a Windows or a POSIX path."""
    return PureWindowsPath(path).name


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def base_style(hl: dict[str, Any]) -> str:
    """The built-in style the analysis ``hl`` ran as: its ``style_base``, else its style; a file
    without ``style`` has the fallback of :func:`cutpoint.styles.style_name` (#1015)."""
    return hl.get("style_base") or style_name(hl)


def _gaming(hl: dict[str, Any]) -> bool:
    return base_style(hl) == "gaming"


def _tags(ev: dict[str, Any]) -> list[str]:
    tags = _dict(_dict(ev.get("settings")).get("ocr")).get("tags")
    return [t for t in tags if isinstance(t, str)] if isinstance(tags, list) else []


def _ocr_stats(ev: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        n: s for n, s in _dict(_dict(ev.get("stats")).get("ocr")).items() if isinstance(s, dict)
    }


def _source_paths(hl: dict[str, Any], ev: dict[str, Any], names: Iterable[str]) -> list[str]:
    """The paths of the sources (of highlights.json, else events.json) with these file names."""
    want = set(names)
    paths = [str(s.get("path")) for s in hl.get("sources") or [] if isinstance(s, dict)]
    paths = paths or [s for s in ev.get("sources") or [] if isinstance(s, str)]
    return [p for p in paths if _name(p) in want]


def _gameplay_hours(stat: dict[str, Any], region: dict[str, Any]) -> float | None:
    hours = region.get("hours")
    if not isinstance(hours, int | float) or isinstance(hours, bool):
        return None
    frames, menu = stat.get("frames"), stat.get("menu_frames")
    if isinstance(frames, int) and frames > 0 and isinstance(menu, int) and 0 <= menu <= frames:
        hours *= 1 - menu / frames
    return float(hours)


def _feed_lines(region: dict[str, Any]) -> Any:
    """The lines a feed region read as a feed: its ``lines`` when it is labelled ``feed``; for
    one labelled ``chat``, those of its ``bands`` kept as a feed (a game log next to stream
    chat, #1532), None without one."""
    if region.get("label") == "feed":
        return region.get("lines")
    bands = region.get("bands")
    if region.get("label") != "chat" or not isinstance(bands, list):
        return None
    kept = [b for b in bands if isinstance(b, dict) and b.get("label") not in (None, "chat")]
    lines = [n for b in kept if isinstance(n := b.get("lines"), int)]
    return sum(lines) if kept and len(lines) == len(kept) else None


def feed_quiet(hl: dict[str, Any], ev: dict[str, Any]) -> list[dict[str, Any]]:
    """A gameplay feed region that reads far fewer lines per gameplay hour than a working one.

    A source the vision model described without mentioning kills is skipped (a game without a
    kill feed), unless the HUD read :data:`FEED_KILL_GAME_MIN_EVENTS` payoff banners outside its feed
    regions.
    """
    if not _gaming(hl):
        return []
    found: list[str] = []
    keys: list[str] = []
    paths = _key_paths(ev)
    told = _vlm_per_key(ev, paths, kills=True)
    described = _vlm_per_key(ev, paths, kills=False)
    hud = _kill_game_reads(ev, paths)
    for key, stat in _ocr_stats(ev).items():
        name = _shown(key, paths)
        if (
            described.get(key, 0)
            and told.get(key, 0) < KILLS_MIN_VLM_MENTIONS
            and hud.get(key, 0) < FEED_KILL_GAME_MIN_EVENTS
        ):
            continue  # the vision model described this source and saw no kills: no kill feed
        for lines, gameplay in quiet_feeds(stat):
            found.append(f"{name}: {lines} lines in {gameplay:.1f} h of gameplay")
            keys.append(key)
            logger.debug("%s: feed %.0f lines/h of gameplay", name, lines / gameplay)
    if not found:
        return []
    return [
        _finding(
            "feed_quiet",
            "The kill feed reads almost nothing ("
            + "; ".join(found)
            + f"; a working one reads over {FEED_QUIET_LINES_PER_HOUR} lines per hour), so kills "
            "and deaths are probably missed",
            "Check the feed region the analysis discovered (its box may be wrong), or ignore "
            "this if the game has no kill feed",
            _key_files(hl, ev, dict.fromkeys(keys), paths),
        )
    ]


def quiet_feeds(stat: dict[str, Any]) -> list[tuple[int, float]]:
    """The feed regions of one source's OCR stats (``stats.ocr.<key>`` of events.json, or the
    stats :func:`cutpoint.events.killfeed.detect_ocr_events` returns) that read under
    :data:`FEED_QUIET_LINES_PER_HOUR` over at least :data:`FEED_MIN_GAMEPLAY_H` of gameplay
    (:func:`_feed_lines`): ``(lines, gameplay hours)`` each."""
    out = []
    for region in _dict(stat.get("feed_regions")).values():
        lines = _feed_lines(_dict(region))
        gameplay = _gameplay_hours(stat, _dict(region))
        if not isinstance(lines, int) or gameplay is None or gameplay < FEED_MIN_GAMEPLAY_H:
            continue
        if lines / gameplay < FEED_QUIET_LINES_PER_HOUR:
            out.append((lines, gameplay))
    return out


def talky_feeds(stat: dict[str, Any]) -> list[tuple[str, int, float]]:
    """The complement of :func:`quiet_feeds`: the feed regions of one source's OCR stats that read
    at least :data:`FEED_QUIET_LINES_PER_HOUR` over at least :data:`FEED_MIN_GAMEPLAY_H` of
    gameplay: ``(region name, lines, gameplay hours)`` each."""
    out = []
    for name, region in _dict(stat.get("feed_regions")).items():
        lines = _dict(region).get("lines")
        gameplay = _gameplay_hours(stat, _dict(region))
        if (
            _dict(region).get("label") != "feed"
            or not isinstance(lines, int)
            or gameplay is None
            or gameplay < FEED_MIN_GAMEPLAY_H
        ):
            continue
        if lines / gameplay >= FEED_QUIET_LINES_PER_HOUR:
            out.append((str(name), lines, gameplay))
    return out


def _feed_kills(ev: dict[str, Any], paths: dict[str, str]) -> Counter[str]:
    """The kill and death rows (:data:`FEED_KILL_TYPES`) the OCR layer read per OCR stats key of
    their source (``paths``: :func:`_key_paths`) inside the source's feed regions."""
    keys = {p: k for k, p in paths.items()}
    stats = _ocr_stats(ev)
    out: Counter[str] = Counter()
    for e in ev.get("events") or []:
        if (
            not isinstance(e, dict)
            or e.get("kind") != "ocr"
            or e.get("type") not in FEED_KILL_TYPES
        ):
            continue
        src = str(e.get("source"))
        key = keys.get(src, _name(src))
        feeds = _dict(_dict(stats.get(key)).get("feed_regions"))
        if _dict(e.get("details")).get("region") in feeds and not _popup_kill(e):
            out[key] += 1
    return out


def feed_no_kills(hl: dict[str, Any], ev: dict[str, Any]) -> list[dict[str, Any]]:
    """A feed region reads many lines (:func:`talky_feeds`) but its source's feed regions gave
    fewer than :data:`KILLS_MIN_READ` kill rows in total, while the game has kills: the payoff
    banners or player popup kills outside the feed (:data:`FEED_KILL_GAME_MIN_EVENTS`) or the vision model's
    descriptions (:data:`KILLS_MIN_VLM_MENTIONS`) show them. The box probably reads another
    panel, or its kill rows are not parsed. :func:`feed_quiet` takes the slow regions."""
    if not _gaming(hl):
        return []
    found: list[str] = []
    keys: list[str] = []
    paths = _key_paths(ev)
    told = _vlm_per_key(ev, paths, kills=True)
    hud = _kill_game_reads(ev, paths)
    kills = _feed_kills(ev, paths)
    for key, stat in _ocr_stats(ev).items():
        talky = talky_feeds(stat)
        if (
            not talky
            or kills.get(key, 0) >= KILLS_MIN_READ
            or (
                hud.get(key, 0) < FEED_KILL_GAME_MIN_EVENTS
                and told.get(key, 0) < KILLS_MIN_VLM_MENTIONS
            )
        ):
            continue
        name = _shown(key, paths)
        for region, lines, gameplay in talky:
            found.append(
                f"{name}: region '{region}' {lines} lines, {kills.get(key, 0)} kills "
                f"in {gameplay:.1f} h of gameplay"
            )
        keys.append(key)
    if not found:
        return []
    return [
        _finding(
            "feed_no_kills",
            "The kill feed reads lines but almost no kills ("
            + "; ".join(found)
            + f"; fewer than {KILLS_MIN_READ} per source) although the game shows kills, so "
            "kills and deaths are probably missed",
            "Check the feed region's box in the HUD preset (it may read another panel, a log or "
            "chat) or that its kill rows use a kill word the parser knows (the preset's "
            "kill_words); or copy the `feed` region from the `proposal.json` of `cutpoint events "
            "<project> --discover-regions` into the preset; ignore this if the game's feed "
            "shows no kills",
            _key_files(hl, ev, dict.fromkeys(keys), paths),
        )
    ]


def feed_misplaced(stat: dict[str, Any], events: list[dict[str, Any]], source: str) -> bool:
    """One source's feed reads almost nothing (:func:`quiet_feeds` of its OCR stats ``stat``)
    while the HUD read at least :data:`FEED_KILL_GAME_MIN_EVENTS` kill-game events outside it
    (:func:`_kill_game_reads` of its OCR ``events``, as events.json has them): the game has
    kills, so the feed region is in the wrong place. The rule :func:`feed_quiet` warns by when
    the vision model saw no kills; the OCR layer discovers such a source's HUD again (#1491)."""
    if not quiet_feeds(stat):
        return False
    key = _name(source)
    ev = {"events": events, "stats": {"ocr": {key: stat}}}
    return _kill_game_reads(ev, {key: source})[key] >= FEED_KILL_GAME_MIN_EVENTS


def _popup_kill(e: dict[str, Any]) -> bool:
    """Whether an events.json entry is a kill of a player popup (#1534), which needs no feed."""
    return (
        e.get("kind") == "ocr"
        and e.get("type") == "kill"
        and _dict(e.get("details")).get("entry") == "popup"
    )


def _popup_kills(ev: dict[str, Any], paths: dict[str, str]) -> Counter[str]:
    """The kills of a player popup (:func:`_popup_kill`) per OCR stats key of their source
    (``paths``: :func:`_key_paths`)."""
    keys = {p: k for k, p in paths.items()}
    out: Counter[str] = Counter()
    for e in ev.get("events") or []:
        if isinstance(e, dict) and _popup_kill(e):
            src = str(e.get("source"))
            out[keys.get(src, _name(src))] += 1
    return out


def _kill_game_reads(ev: dict[str, Any], paths: dict[str, str]) -> Counter[str]:
    """The payoff banners (a label that starts with one of
    :data:`~cutpoint.events.eventtypes.PAYOFF_BANNERS`) and the kills of a player popup no feed
    kill took (:func:`_popup_kill`) per OCR stats key of their source (``paths``:
    :func:`_key_paths`), read outside the source's feed regions
    (``stats.ocr.<key>.feed_regions``)."""
    from cutpoint.events.eventtypes import PAYOFF_BANNERS  # noqa: PLC0415 - events on demand

    keys = {p: k for k, p in paths.items()}
    stats = _ocr_stats(ev)
    out: Counter[str] = Counter()
    for e in ev.get("events") or []:
        if not isinstance(e, dict) or e.get("kind") != "ocr":
            continue
        payoff = e.get("type") == "banner" and str(e.get("label") or "").upper().startswith(
            PAYOFF_BANNERS
        )
        if not (payoff or _popup_kill(e)):
            continue
        src = str(e.get("source"))
        key = keys.get(src, _name(src))
        feeds = _dict(_dict(stats.get(key)).get("feed_regions"))
        if _dict(e.get("details")).get("region") not in feeds:
            out[key] += 1
    return out


def _key_paths(ev: dict[str, Any]) -> dict[str, str]:
    """The source path of each OCR stats key of events.json (the file name, or for a name two
    sources share the name and a digest, :func:`cutpoint.events.menu_spans.ocr_stats_key`)."""
    from cutpoint.events.menu_spans import ocr_stats_key  # noqa: PLC0415 - events on demand

    paths = [s for s in ev.get("sources") or [] if isinstance(s, str)]
    return {ocr_stats_key(p, paths): p for p in paths}


def _vlm_per_key(ev: dict[str, Any], paths: dict[str, str], kills: bool) -> Counter[str]:
    """The VLM descriptions (``kills``: those that mention a kill) per OCR stats key of their
    source (``paths``: :func:`_key_paths`), and for a key that is not the file name under the
    name too (an events.json from before same-named sources had keys of their own)."""
    keys = {p: k for k, p in paths.items()}
    out: Counter[str] = Counter()
    for e in ev.get("events") or []:
        if not isinstance(e, dict) or e.get("kind") != "vlm":
            continue
        if kills and not KILL_WORDS.search(str(e.get("description") or "")):
            continue
        src = str(e.get("source"))
        key = keys.get(src, _name(src))
        out[key] += 1
        if key != _name(src):
            out[_name(src)] += 1
    return out


def _shown(key: str, paths: dict[str, str]) -> str:
    """The file name of the source of an OCR stats key (an unknown key as it is)."""
    return _name(paths[key]) if key in paths else key


def _key_files(
    hl: dict[str, Any], ev: dict[str, Any], keys: Iterable[str], paths: dict[str, str]
) -> list[str]:
    """The source paths of OCR stats keys: by ``paths``, else by file name."""
    keys = list(keys)
    known = [paths[k] for k in keys if k in paths]
    return known + _source_paths(hl, ev, [k for k in keys if k not in paths])


def _vlm_kills(ev: dict[str, Any]) -> Counter[str]:
    """The VLM descriptions that mention a kill, per source file name."""
    return Counter(
        _name(str(e.get("source")))
        for e in ev.get("events") or []
        if isinstance(e, dict)
        and e.get("kind") == "vlm"
        and KILL_WORDS.search(str(e.get("description") or ""))
    )


def feed_missing(hl: dict[str, Any], ev: dict[str, Any]) -> list[dict[str, Any]]:
    """The player set ``player_tags`` and the vision model describes kills in a source, but the
    HUD read found no feed region in it (``player_tags`` is a global setting: a game without
    kills stays quiet). A source whose player popup read kills (:func:`_popup_kill`) is
    skipped: its kills are read without a feed."""
    if not _gaming(hl) or not _tags(ev):
        return []
    paths = _key_paths(ev)
    told = _vlm_per_key(ev, paths, kills=True)
    popups = _popup_kills(ev, paths)
    keys = []
    for key, stat in _ocr_stats(ev).items():
        if popups.get(key, 0):
            continue
        regions = stat.get("feed_regions")
        frames, menu = stat.get("frames"), stat.get("menu_frames") or 0
        if (
            isinstance(regions, dict)  # an older file has none: skipped
            and not regions
            and isinstance(frames, int)
            and frames > 0
            and isinstance(menu, int)
            and menu < frames
            and told.get(key, 0) >= KILLS_MIN_VLM_MENTIONS
        ):
            keys.append(key)
    if not keys:
        return []
    return [
        _finding(
            "feed_missing",
            "No kill feed region was found in "
            + ", ".join(_shown(k, paths) for k in keys)
            + ", so no kills are read "
            "although player_tags is set",
            "Move or rename the game's HUD preset (`<presets>/<game>.json` or the project's "
            "`hud_presets/<game>.json`) and run `cutpoint events <project>` again so discovery "
            "makes a new one, or copy the `feed` region from the `proposal.json` of `events "
            "--discover-regions` into the preset; ignore this if the game has no kill feed "
            "(a game that shows the player's kills in a popup near the centre gets a "
            "player_popup region when the vision model labels the HUD)",
            _key_files(hl, ev, keys, paths),
        )
    ]


def _feed_read_no_kills(ev: dict[str, Any]) -> bool:
    """The feed parsed no kill event although the vision model's descriptions mention at least
    :data:`KILLS_MIN_VLM_MENTIONS` kills (shared by ``feed_state`` and ``kills_uncredited``)."""
    read = any(
        isinstance(e, dict) and e.get("kind") == "ocr" and e.get("type") in KILL_TYPES
        for e in ev.get("events") or []
    )
    return not read and sum(_vlm_kills(ev).values()) >= KILLS_MIN_VLM_MENTIONS


def _feed_no_kills_sources(ev: dict[str, Any], paths: dict[str, str]) -> Counter[str]:
    """The vision kill mentions of each source (OCR stats key, ``paths``: :func:`_key_paths`)
    that has no OCR kill event although its descriptions mention at least
    :data:`KILLS_MIN_VLM_MENTIONS` kills."""
    keys = {p: k for k, p in paths.items()}
    read: set[str] = set()
    told: Counter[str] = Counter()
    for e in ev.get("events") or []:
        if not isinstance(e, dict):
            continue
        src = str(e.get("source"))
        key = keys.get(src, _name(src))
        if e.get("kind") == "ocr" and e.get("type") in KILL_TYPES:
            read.add(key)
        elif e.get("kind") == "vlm" and KILL_WORDS.search(str(e.get("description") or "")):
            told[key] += 1
    return Counter({k: c for k, c in told.items() if k not in read and c >= KILLS_MIN_VLM_MENTIONS})


def _vlm_kills_per_key(ev: dict[str, Any], paths: dict[str, str]) -> Counter[str]:
    """The VLM descriptions that mention a kill per OCR stats key of their source."""
    keys = {p: k for k, p in paths.items()}
    return Counter(
        keys.get(str(e.get("source")), _name(str(e.get("source"))))
        for e in ev.get("events") or []
        if isinstance(e, dict)
        and e.get("kind") == "vlm"
        and KILL_WORDS.search(str(e.get("description") or ""))
    )


def feed_state(ev: dict[str, Any] | None, hl: dict[str, Any] | None) -> str:
    """Whether the kill feed was read, for the AI Chat, from what the analysis recorded: ``none``
    (not a gameplay or funny analysis, and no feed region recorded: kills are no concern), ``""`` (no events.json), ``no_tags``
    (``player_tags`` unset: no kill can be credited to the player), ``not_read`` (no feed region
    with lines, the self-checks ``feed_missing``, ``feed_quiet`` or ``feed_no_kills`` found it, or
    the feed parsed no kill although the vision model's descriptions mention many: see
    :func:`_feed_read_no_kills`) or ``read``."""
    if not isinstance(hl, dict):
        return "none"
    # a gameplay project re-ranked to another style (rerank writes its base) keeps its feed
    feed = any(
        isinstance(s.get("feed_regions"), dict) and s["feed_regions"]
        for s in _ocr_stats(ev if isinstance(ev, dict) else {}).values()
    )
    if base_style(hl) not in ("gaming", "funny") and not feed:
        return "none"
    if not isinstance(ev, dict) or not ev:
        return ""
    if not _tags(ev):
        return "no_tags"
    found = _dict(hl.get("settings")).get("self_checks")
    codes = (
        {f.get("code") for f in found if isinstance(f, dict)} if isinstance(found, list) else set()
    )
    if codes & {"feed_quiet", "feed_no_kills", "feed_missing"}:
        return "not_read"
    if _feed_read_no_kills(ev):
        return "not_read"
    for stat in _ocr_stats(ev).values():
        for region in _dict(stat.get("feed_regions")).values():
            lines = _feed_lines(_dict(region))
            if isinstance(lines, int) and lines > 0:
                return "read"
    return "not_read"


def _flagged(e: dict[str, Any], flag: str) -> bool:
    return bool(e.get(flag) or _dict(e.get("details")).get(flag))


def kills_uncredited(hl: dict[str, Any], ev: dict[str, Any]) -> list[dict[str, Any]]:
    """``player_tags`` is set and kills were seen (read by the feed, or told by the vision
    model), but none is credited to the player anywhere in the project."""
    tags = _tags(ev)
    if not _gaming(hl) or not tags:
        return []
    events = [e for e in ev.get("events") or [] if isinstance(e, dict)]
    read = [e for e in events if e.get("kind") == "ocr" and e.get("type") in KILL_TYPES]
    credited = sum(_flagged(e, "player_kill") for e in read)
    for c in hl.get("candidates") or []:
        n = _dict(_dict(c.get("signals")).get("events")).get("player_kills")
        credited += n if isinstance(n, int) and not isinstance(n, bool) else 0
    paths = _key_paths(ev)
    silent = _feed_no_kills_sources(ev, paths)  # per source: kept when another is credited
    if not silent and _feed_read_no_kills(ev):  # thin spread: no kill read in the project
        silent = _vlm_kills_per_key(ev, paths)
    if credited and not silent:
        return []
    if silent:
        hint = (
            "Check the kill feed region in the HUD preset: the feed may be missing from the "
            "preset, misread, or hidden by an overlay such as a webcam or chat; or copy the "
            "`feed` region from the `proposal.json` of `cutpoint events <project> "
            "--discover-regions` into the preset (see feed_quiet and feed_no_kills); a game "
            "that shows the player's kills in a popup near the centre needs that region "
            "labelled player_popup"
        )
        elsewhere = sum(_vlm_kills(ev).values()) - sum(silent.values())
        if (
            not credited
            and read
            and (len(read) >= KILLS_MIN_READ or elsewhere >= KILLS_MIN_VLM_MENTIONS)
        ):  # other sources read kills, none credited
            hint += (
                "; the kills other sources read are credited to nobody: check player_tags in "
                "config.json against the name in the kill feed"
            )
        return [
            _finding(
                "kills_uncredited",
                "The kill feed region read no kills in "
                + ", ".join(_shown(k, paths) for k in silent)
                + f" although the vision model's descriptions mention {sum(silent.values())} "
                f"kill(s) there, so there was nothing to credit to {', '.join(tags)}",
                hint,
                _key_files(hl, ev, silent, paths),
            )
        ]
    told = sum(_vlm_kills(ev).values())
    if len(read) < KILLS_MIN_READ and told < KILLS_MIN_VLM_MENTIONS:
        return []
    seen = (
        f"the feed read {len(read)} kill(s)"
        if len(read) >= KILLS_MIN_READ
        else f"the vision model's descriptions mention {told} kill(s)"
    )
    return [
        _finding(
            "kills_uncredited",
            f"No kill is credited to {', '.join(tags)} although {seen}",
            "Check player_tags in config.json against the name in the kill feed, and that the "
            "kill feed region reads the lines (see feed_quiet and feed_no_kills); kills in the player's own popup "
            "near the centre count without player_tags once its region is labelled "
            "player_popup",
            _source_paths(hl, ev, [_name(str(s)) for s in ev.get("sources") or []]),
        )
    ]


def top_moments(hl: dict[str, Any]) -> list[dict[str, Any]]:
    """The best ``suggested_top`` candidates (at least :data:`SIGNAL_MIN_MOMENTS`, else
    :data:`SIGNAL_DEFAULT_MOMENTS`), in rank order."""
    cands = [c for c in hl.get("candidates") or [] if isinstance(c, dict)]
    top = hl.get("suggested_top")
    if isinstance(top, int) and not isinstance(top, bool) and top > 0:
        return cands[: max(top, SIGNAL_MIN_MOMENTS)]
    return cands[:SIGNAL_DEFAULT_MOMENTS]


def _reasons(c: dict[str, Any], ocr: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """What a moment was ranked for: the evidence kinds of its events
    (counted above zero, plus the nominating ones) and the OCR texts near it."""
    from cutpoint.events.scoring import EVIDENCE_KEYS, LOOKAHEAD_S  # noqa: PLC0415

    out: set[tuple[str, str]] = set()
    ev = _dict(_dict(c.get("signals")).get("events"))
    for k in EVIDENCE_KEYS:
        v = ev.get(k)
        if isinstance(v, int | float) and not isinstance(v, bool) and v > 0:
            out.add(("event", k))
    for k in ev.get("nominated") or []:
        if isinstance(k, str):
            out.add(("event", k))
    try:
        start, end = float(c["start"]), float(c["end"]) + LOOKAHEAD_S
    except (KeyError, TypeError, ValueError):
        return out
    for e in ocr:
        text = " ".join(str(e.get("label") or "").casefold().split())
        if (
            e.get("source") == c.get("source")
            and len(text) >= OCR_TEXT_MIN_CHARS
            and isinstance(e.get("start"), int | float)
            and start <= e["start"] <= end
        ):
            out.add(("OCR text", text))
    return out


def signal_dominates(hl: dict[str, Any], ev: dict[str, Any] | None) -> list[dict[str, Any]]:
    """One OCR text or kind of event evidence behind most of the top moments."""
    top = top_moments(hl)
    if len(top) < SIGNAL_MIN_MOMENTS:
        return []
    ocr = [
        e for e in _dict(ev).get("events") or [] if isinstance(e, dict) and e.get("kind") == "ocr"
    ]
    counts: Counter[tuple[str, str]] = Counter()
    for c in top:
        counts.update(_reasons(c, ocr))
    need = max(SIGNAL_MIN_COUNT, int(SIGNAL_SHARE * len(top)) + 1)  # more than the share
    over = [(kind, key, n) for (kind, key), n in counts.most_common() if n >= need]
    if not over:
        return []
    what = "; ".join(f"{kind} {key!r} in {n}" for kind, key, n in over[:5])
    return [
        _finding(
            "signal_dominates",
            f"One signal is behind most of the top {len(top)} moments ({what})",
            "Check it is real and not a misread (a caption read as an announcement, a common "
            "word as a keyword); the ranking was not changed",
        )
    ]


def _detected_label(c: dict[str, Any]) -> bool:
    """The label of ``c`` is named by an OCR or VLM detection: not a fallback, a reaction or one
    of the candidate's own keyword phrases (ASCII in an analysis before #1745). Read from where
    the analysis recorded it took the label (``label_source``, a VLM window's ``label_vlm``, a
    ``dialogue_title``); a candidate without ``label_source`` (an older analysis) is judged from
    its keywords, which are only the top five."""
    label = c.get("label")
    if not isinstance(label, str) or not label:
        return False
    if GENERIC_LABEL.fullmatch(label) or label in REACTION_LABELS:
        return False
    source = c.get("label_source")
    if isinstance(source, str) and source in LABEL_SOURCES:  # else judged as an older file
        title = c.get("dialogue_title")
        return (
            label == c.get("label_vlm")
            or (isinstance(title, str) and label == title_slug(title, default=""))
            or source in DETECTION_SOURCES
        )
    words = _dict(c.get("signals")).get("keywords") or []
    slugs = {slug(k) for k in words if isinstance(k, str) for slug in (slugify, ascii_slug)}
    return label not in slugs


def label_dominates(hl: dict[str, Any]) -> list[dict[str, Any]]:
    """One detection-named label (:func:`_detected_label`) on more than :data:`LABEL_SHARE` of the
    candidates."""
    if base_style(hl) == "action-cam":
        return []  # its labels name telemetry (``fast``, ``carve``), not a detection
    cands = [c for c in hl.get("candidates") or [] if isinstance(c, dict)]
    if len(cands) < LABEL_MIN_CANDIDATES:
        return []
    counts = Counter(c["label"] for c in cands if _detected_label(c))
    over = [(label, n) for label, n in counts.most_common() if n > LABEL_SHARE * len(cands)]
    if not over:
        return []
    what = ", ".join(f"{label!r} on {n} of {len(cands)}" for label, n in over)
    return [
        _finding(
            "label_dominates",
            f"One label names a large share of the moments ({what})",
            "That detection may be firing on everything; check what it reads in events.json",
        )
    ]


def run(hl: dict[str, Any], ev: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Every check over the analysis ``hl`` and its events.json object ``ev`` (None: without
    events); the findings, in a fixed order. Reads only; never raises on a malformed file."""
    ev = ev if isinstance(ev, dict) else {}
    found: list[dict[str, Any]] = []
    checks = (
        lambda: feed_quiet(hl, ev),
        lambda: feed_no_kills(hl, ev),
        lambda: feed_missing(hl, ev),
        lambda: kills_uncredited(hl, ev),
        lambda: signal_dominates(hl, ev),
        lambda: label_dominates(hl),
    )
    for check in checks:
        try:
            found += check()
        except (AttributeError, KeyError, TypeError, ValueError):  # a file of an odd shape
            logger.debug("self-check skipped", exc_info=True)
    return found


def apply(hl: dict[str, Any], ev: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Run :func:`run` and report it: ``hl["settings"]["self_checks"]`` (in place; the caller
    saves it), one WARNING per finding and a ``--json`` warning each. Also copies the sources
    whose HUD the OCR layer discovered again for a misplaced feed (:func:`feed_misplaced`;
    events.json ``settings.feed_rediscovered``) into ``hl["settings"]["feed_rediscovered"]``
    (absent when none), and likewise the HUD presets a vision timeout left incomplete that the
    OCR layer read with (events.json ``settings.discovery_cut_short``, #1759). Changes nothing
    else."""
    found = run(hl, ev)
    jsonout.drop_warnings(CODES)  # edit: the events step's findings replace the analysis's
    settings = hl.setdefault("settings", {})
    for key in ("feed_rediscovered", "discovery_cut_short"):
        got = _dict(_dict(ev).get("settings")).get(key)
        if isinstance(got, list) and got:
            settings[key] = got
        else:
            settings.pop(key, None)
    if found:
        settings["self_checks"] = found
    else:  # a finding of an earlier run is stale
        settings.pop("self_checks", None)
    for f in found:
        text = f"{f['message']}. {f['hint']}"
        logger.warning("%s", text)
        jsonout.warn(f["code"], text, f["files"])
    return found
