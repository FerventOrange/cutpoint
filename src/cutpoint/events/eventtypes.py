"""Event types: how OCR events are scored, extended and seeded, defined as data.

An event type matches OCR events (``when``) and says what they are worth:
``score`` points per event (at most ``max`` counted) and ``reaction`` points
once per candidate when a reaction follows one of its events, both in
:func:`cutpoint.events.scoring.event_boost` and both only for the project
styles listed in ``styles`` (unset: every style), whether the event is a payoff
for clip tails (``payoff``, ``tail_s``, :mod:`cutpoint.events.tails`) and its
priority as a VLM window seed (``seed``, :mod:`cutpoint.events.vlm_windows`).
A built-in type can also space its moment seeds (``seed_gap_s``,
:func:`cutpoint.events.scoring.seeds`) or be boost-only (``nominate`` false): it adds its points
to candidates that exist but never makes a moment seed or a VLM window seed.

HUD presets can define their own types in an ``events`` list::

    "events": [
      {"name": "objective", "when": [{"type": "banner", "prefix": ["OBJECTIVE CAPTURED"]}],
       "score": 6, "max": 2, "payoff": true, "tail_s": 2.5, "seed": 1.5,
       "reaction": 4, "styles": ["funny", "gaming"]}
    ]

A matcher takes the event ``type`` plus one of ``prefix`` / ``contains``
(upper-case label text) or ``flag`` (``player``, ``teamkill``,
``player_kill``, ...; several space-separated flags must all hold, ``!flag``
must be false). Preset types are checked before
:data:`DEFAULT_EVENT_TYPES` and replace a default with the same name; the
first matching type wins, whatever the project style (``styles`` gates the
points and the VLM seed). Unset ``payoff`` / ``tail_s`` / ``seed`` keep the
built-in rules, so the defaults reproduce the original behaviour exactly,
except that the player's own deaths no longer count as player kills, a self-kill counts as
``self_kills`` (half a kill) instead, in the ``funny`` style a death
followed by a reaction adds ``player_deaths``' reaction points, on-screen score changes count
as ``score_changes`` and learned on-screen announcements as ``announcements``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cutpoint.events import regions
from cutpoint.events.layers import OVERLAY_STYLES
from cutpoint.events.regions import HudPreset, as_list, game_key_for_path, load_preset
from cutpoint.styles import style_names

logger = logging.getLogger(__name__)

# The one banner list (#1085 A165): banner phrase -> its VLM window seed priority
# (vlm_windows._seed_priority: the highest of the phrases a banner's text holds as whole words),
# None for a banner that is neither a seed nor a payoff (only when it is the whole text). The
# phrases with a seed are the payoff banners (scoring "banners", clip tails: a banner text that
# starts with one, :data:`PAYOFF_BANNERS`).
BANNER_PAYOFFS: dict[str, float | None] = {
    "WON ROUND": 1.3,
    "ROUND WON": 1.3,
    "LOST ROUND": 1.3,
    "ROUND LOST": 1.3,
    "VICTORY": 1.3,
    "DEFEAT": 1.3,
    "ACE": 2.0,
    "CLUTCH": 2.0,
    "TARGET DESTROYED": 0.6,
    "SHOT DOWN": 0.6,
    "MISSION ACCOMPLISHED": 0.6,
    # generic and verb-style feed banners
    "YOU HAVE BEEN DESTROYED": 0.6,
    "CREW KNOCKED OUT": 0.6,
    "MISSION FAILED": 0.6,
    "MISSION COMPLETE": 0.6,
    "YOU DIED": 0.6,
    "DOUBLE KILL": 0.6,
    "TRIPLE KILL": 0.6,
    "MULTI KILL": 0.6,
    # shown while a round or match is still open: no seed, no payoff
    "MATCH POINT": None,
    "OVERTIME": None,
    "ELIMINATED": None,
}
PAYOFF_BANNERS = tuple(k for k, v in BANNER_PAYOFFS.items() if v is not None)
BANNER_SEED = 0.6  # VLM seed of any other banner
MAX_SCORE = 12.0  # custom types: points per event, and reaction points
MAX_COUNT = 3  # custom types: events counted per candidate
MAX_TAIL_S = 10.0  # custom types: reaction kept after a payoff, seconds
MAX_SEED = 3.0  # custom types: VLM seed priority (the built-in tiers top out at 2.0)
# Other evidence fields of ``signals.events`` (scoring.rescore_highlights); a type
# with one of these names would overwrite them. Names ending in ``_reaction`` are
# reserved too: ``<type>_reaction`` is the reaction evidence key of a type.
RESERVED_NAMES = frozenset({"laughter", "scream", "boost", "vlm"})
MATCH_KINDS = ("ocr", "audio")  # what a matcher's ``kind`` may be


@dataclass(frozen=True)
class Matcher:
    """One ``when`` entry: an OCR event ``type`` plus an optional text or flag test.

    With ``kind`` ``"audio"`` it matches audio events instead, ``type`` being the sound's label
    (``Explosion``); the flags are the layer's fields as for OCR (``confirmed``).
    """

    type: str
    prefix: tuple[str, ...] = ()
    contains: tuple[str, ...] = ()
    flag: str = ""
    kind: str = "ocr"

    def matches(self, e: dict[str, Any]) -> bool:
        """Whether an events.json entry or a raw layer-1 OCR or audio event matches."""
        if e.get("kind") != self.kind:
            return False
        if (e.get("label") if self.kind == "audio" else e.get("type")) != self.type:
            return False
        label = (e.get("label") or e.get("text") or "").upper()
        if self.prefix and not any(label.startswith(p) for p in self.prefix):
            return False
        if self.contains and not any(c in label for c in self.contains):
            return False
        # events.json keeps layer fields under "details"; layer-1 events have them flat
        flags = e["details"] if isinstance(e.get("details"), dict) else e
        return all(
            not flags.get(f[1:]) if f.startswith("!") else bool(flags.get(f))
            for f in self.flag.split()
        )


@dataclass(frozen=True)
class EventType:
    """A named class of OCR events and what it is worth.

    Attributes:
        name: Evidence key in ``signals.events`` (``player_kills``, ...).
        when: Matchers; any one matching is enough.
        score: Boost points per event (None: no boost, no evidence key).
        max: Events counted per candidate.
        reaction: Boost points added once per candidate when a reaction (laughter,
            a scream, or speech after a pause; see
            :func:`cutpoint.events.scoring.has_reaction`) follows one of its
            events (None: none, no ``<name>_reaction`` evidence key).
        styles: Project styles in which ``score`` and ``reaction`` apply (None:
            every style); a learned style counts by its name or its base.
            Matching ignores it.
        payoff: Clip-tail payoff (None: the built-in rule of :func:`tails.is_payoff`).
        tail_s: Reaction kept after the payoff (None: ``EventTailSettings.pad``).
        seed: VLM window seed priority (None: the built-in rule).
        seed_gap_s: Moment seeds of this type in one source at least this far apart, the best
            kept (None: no limit; :func:`cutpoint.events.scoring.seeds`). Not read from preset
            JSON.
        nominate: False: boost-only. The type adds its ``score`` to candidates that already exist
            but never nominates one (:func:`cutpoint.events.scoring.seeds`) or seeds a VLM
            window, whatever its ``seed``. Not read from preset JSON.
        damp_repeats: Each event counts less the more often its text is shown in the source
            (:func:`cutpoint.events.scoring.repeat_weights`, #1071): a caption the game shows
            every round is filler. Not read from preset JSON.
    """

    name: str
    when: tuple[Matcher, ...]
    score: float | None = None
    max: int = 1
    payoff: bool | None = None
    tail_s: float | None = None
    seed: float | None = None
    reaction: float | None = None
    styles: tuple[str, ...] | None = None
    seed_gap_s: float | None = None
    nominate: bool = True
    damp_repeats: bool = False

    def matches(self, e: dict[str, Any]) -> bool:
        """Whether any matcher matches the event."""
        return any(m.matches(e) for m in self.when)

    def applies(self, *names: str) -> bool:
        """Whether ``score`` and ``reaction`` count in a project whose style has one of
        ``names`` (its name and base); a type limited to some styles never counts
        without names."""
        return self.styles is None or any(n in self.styles for n in names)


# Order reproduces the original scoring chain: a teamkill before the player's
# kills, then payoff banners and multikills. Banners are matched with
# startswith on their label. The player's own deaths (victim, not also killer)
# match "player_deaths" first, in every style: no per-event boost and no count
# key; in the funny style a reaction after the death (a friend's "look out"
# after it already happened) adds 8 points. The unset payoff / seed keep the
# built-in rules (a tail payoff, seed 1.2 for player rows). Self-kills (the player is killer
# and victim) come after teamkills and before both: their own type, worth half
# a kill, a tail payoff and a seed like a death. Player kills: kills by the
# player (``player_kill``). Score changes: an on-screen number that stepped by one (``score``
# events of a "score" region, :class:`cutpoint.events.score_readout.ScoreTracker`), worth a kill
# each, at most 3 counted, a tail payoff, a seed like a round banner and at most one moment
# seed a minute per source. Announcements: big-text lines (never notices) the OCR
# layer learned as pop-ups that come back all through the source (``announce``,
# :func:`cutpoint.events.tracker.learn_announcements`), half a kill each, at most 2 counted, no tail
# payoff. Boost-only: they add points to candidates that exist and never nominate a moment or seed a
# VLM window. Repeat-damped (#1071): a line shown often in a source (a phase or team caption
# every round) counts less each time; banners, kills and score changes are outcomes, not
# filler, and keep their weight however often they come.
# Explosions (#801): a heard boom with a loudness jump out of ongoing
# sound (``confirmed``, :mod:`cutpoint.events.explosions`): two thirds of a kill,
# at most 2 counted, a VLM seed a little below a player kill; only where blasts are moments
# (gaming, action, sport), not in the funny or talk styles.
# Overlays of non-gameplay footage (#1069 (c), :mod:`cutpoint.events.overlays`): the vision model
# points at them, OCR reads them. Boost-only (no moment or VLM seed, no tail payoff), each type
# only in the styles of its kind (:data:`cutpoint.events.layers.OVERLAY_STYLES`), and together at
# most OVERLAY_MAX_POINTS on a moment (:func:`cutpoint.events.scoring.event_boost`): a score
# change of a scoreboard (a ``score`` event flagged ``overlay``, as the HUD's score readout makes
# it), a peak of a gauge (speed, altitude) and a lower-third (a name or title) coming on screen,
# the last weak and repeat-damped. They come first: they match flagged overlay events only.
OVERLAY_MAX_POINTS = 3.0
OVERLAY_TYPES: tuple[EventType, ...] = (
    EventType(
        "overlay_scores",
        (Matcher("score", flag="overlay"),),
        score=3.0,
        max=1,
        payoff=False,
        styles=OVERLAY_STYLES.get("scoreboard", ()),
        nominate=False,
    ),
    EventType(
        "overlay_gauges",
        (Matcher("gauge_peak", flag="overlay"),),
        score=2.0,
        max=1,
        payoff=False,
        styles=OVERLAY_STYLES.get("gauge", ()),
        nominate=False,
    ),
    EventType(
        "overlay_lower_thirds",
        (Matcher("lower_third", flag="overlay"),),
        score=1.0,
        max=1,
        payoff=False,
        styles=OVERLAY_STYLES.get("lower_third", ()),
        nominate=False,
        damp_repeats=True,
    ),
)
OVERLAY_TYPE_NAMES = frozenset(t.name for t in OVERLAY_TYPES)
DEFAULT_EVENT_TYPES: tuple[EventType, ...] = (
    *OVERLAY_TYPES,
    EventType(
        "teamkills",
        (Matcher("kill", flag="teamkill"),),
        score=12.0,
        max=1,
    ),
    EventType(
        "self_kills",
        (Matcher("kill", flag="player_kill player_death"),),
        score=3.0,
        max=3,
    ),
    EventType(
        "player_deaths",
        (Matcher("kill", flag="player_death !player_kill"),),
        reaction=8.0,
        styles=("funny",),
    ),
    EventType(
        "player_kills",
        (Matcher("kill", flag="player_kill"),),
        score=6.0,
        max=3,
    ),
    EventType(
        "banners",
        (Matcher("banner", prefix=PAYOFF_BANNERS), Matcher("multikill")),
        score=6.0,
        max=2,
    ),
    EventType(
        "score_changes",
        (Matcher("score"),),
        score=6.0,
        max=3,
        payoff=True,
        seed=1.3,
        seed_gap_s=60.0,
    ),
    EventType(
        "announcements",
        (Matcher("bigtext", flag="announce"),),
        score=3.0,
        max=2,
        nominate=False,
        damp_repeats=True,
    ),
    EventType(
        "explosions",
        (Matcher("Explosion", flag="confirmed", kind="audio"),),
        score=4.0,
        max=2,
        seed=1.0,
        styles=("gaming", "action", "sport"),
    ),
)


def _strs(v: Any) -> tuple[str, ...]:
    return tuple(str(x).upper() for x in as_list(v))


def _num(v: Any) -> float | None:
    return None if v is None or isinstance(v, bool) else float(v)


def _clamp(v: float | None, hi: float) -> float | None:
    return None if v is None else max(0.0, min(hi, v))


def _styles(v: Any) -> tuple[str, ...] | None:
    """``styles`` from preset JSON: a name or a list of names (empty: every style)."""
    names = tuple(str(x) for x in as_list(v))
    unknown = [n for n in names if n not in style_names()]
    if unknown:
        raise ValueError(f"unknown style(s) {unknown}; choose from {style_names()}")
    return names or None


def from_dict(data: dict[str, Any]) -> EventType:
    """An :class:`EventType` from preset JSON; ``score`` and ``reaction`` are clamped
    to 0-12, ``max`` to 1-3, ``tail_s`` to 0-10 and ``seed`` to 0-3.

    Raises:
        ValueError, TypeError, KeyError: When the entry is malformed (also: a name
            in :data:`RESERVED_NAMES`, a ``payoff`` that is not a JSON bool, a
            ``flag`` token that is a lone ``!`` or starts with ``!!``, a
            ``styles`` entry that is not a built-in or learned style).
    """
    when = tuple(
        Matcher(
            str(m["type"]),
            prefix=_strs(m.get("prefix")),
            contains=_strs(m.get("contains")),
            flag=str(m.get("flag") or ""),
            kind=str(m.get("kind") or "ocr"),
        )
        for m in data["when"]
    )
    if not data.get("name") or not when:
        raise ValueError("an event type needs a name and at least one matcher")
    for m in when:
        if m.kind not in MATCH_KINDS:
            raise ValueError(f"kind must be one of {MATCH_KINDS}, not {m.kind!r}")
        if any(f == "!" or f.startswith("!!") for f in m.flag.split()):
            raise ValueError(f"bad flag {m.flag!r}")
    name = str(data["name"])
    if name in RESERVED_NAMES:
        raise ValueError(f"the name {name!r} is reserved")
    if name.endswith("_reaction"):
        raise ValueError(f"the name {name!r} is reserved (ends in _reaction)")
    payoff = data.get("payoff")
    if payoff is not None and not isinstance(payoff, bool):
        raise ValueError(f"payoff must be true or false, not {payoff!r}")
    return EventType(
        name,
        when,
        score=_clamp(_num(data.get("score")), MAX_SCORE),
        max=max(1, min(MAX_COUNT, int(data.get("max", 1)))),
        payoff=payoff,
        tail_s=_clamp(_num(data.get("tail_s")), MAX_TAIL_S),
        seed=_clamp(_num(data.get("seed")), MAX_SEED),
        reaction=_clamp(_num(data.get("reaction")), MAX_SCORE),
        styles=_styles(data.get("styles")),
    )


_warned_types: set[tuple[str, str]] = set()  # (path, game) of presets already warned about
_warned_resolve: set[tuple[str, str]] = set()  # (game, error) resolve already warned about


def new_run() -> None:
    """Forget the presets warned about: each run (a command, a UI re-rank preview) warns again,
    once per preset and error (HUD preset file warnings too), also in a process that ran before (``cutpoint ui``, #1226)."""
    _warned_types.clear()
    _warned_resolve.clear()
    regions.new_run()


def types_for(preset: HudPreset | None) -> tuple[EventType, ...]:
    """The preset's event types (invalid entries skipped) followed by the defaults it
    does not replace."""
    custom: list[EventType] = []
    warn_key = (str(preset.path), preset.game) if preset else None
    for d in preset.events if preset else ():
        try:
            custom.append(from_dict(d))
        except (ValueError, TypeError, KeyError, AttributeError) as err:
            if warn_key not in _warned_types:
                logger.warning(
                    "Ignoring invalid event type %r in HUD preset %s: %s", d, preset.game, err
                )
    if warn_key:
        _warned_types.add(warn_key)
    names = {t.name for t in custom}
    return (*custom, *(t for t in DEFAULT_EVENT_TYPES if t.name not in names))


def first_match(types: tuple[EventType, ...], e: dict[str, Any]) -> EventType | None:
    """The first type matching ``e`` (None if none does)."""
    return next((t for t in types if t.matches(e)), None)


def resolve(project: Path, ev_json: dict[str, Any]) -> dict[str, tuple[EventType, ...]]:
    """Event types per source of an events.json, from each source's HUD preset.

    The preset is looked up like the OCR layer did (``settings.ocr.game``, the
    project and the source path). Never raises: sources whose preset cannot be
    loaded get :data:`DEFAULT_EVENT_TYPES`, with one WARNING (and ``--json`` warning
    ``preset_unreadable``) per game and error.
    """
    game = (((ev_json.get("settings") or {}).get("ocr")) or {}).get("game")
    by_game: dict[str, tuple[EventType, ...]] = {}
    out: dict[str, tuple[EventType, ...]] = {}
    for e in ev_json.get("events", []):
        src = e.get("source")
        if src in out:
            continue
        key = game
        try:
            key = game_key_for_path(str(src), game, project)
            if key not in by_game:
                by_game[key] = types_for(load_preset(key, project))
            out[src] = by_game[key]
        except Exception as err:  # noqa: BLE001 - a broken preset must not break scoring/clips
            warn_key = (str(key), str(err))
            if warn_key not in _warned_resolve:
                _warned_resolve.add(warn_key)
                logger.warning(
                    "Event types of %s: the HUD preset of %s could not be read (%s); "
                    "the default event types are used",
                    Path(str(src)).name,
                    key,
                    err,
                )
                from cutpoint import jsonout  # noqa: PLC0415

                jsonout.warn(
                    "preset_unreadable",
                    f"HUD preset {key} could not be read ({err}); default event types used",
                    [str(src)],
                )
            out[src] = DEFAULT_EVENT_TYPES
    return out
