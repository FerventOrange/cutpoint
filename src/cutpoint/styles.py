"""Style presets controlling how highlight candidates are scored and cut."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from cutpoint import cache, features, paths, state
from cutpoint.jsonout import ArgumentError

logger = logging.getLogger(__name__)


# Keyword patterns: a trailing "*" means prefix match ("fuck*" matches "fucking").
# Profanity is everyday filler in gaming voice chat. Styles with
# ``profanity_alone=False`` only count these when another cue is nearby.
PROFANITY = {"fuck*": 0.8, "shit*": 0.6, "damn*": 0.4}
_EXCLAIM = {"wtf": 1.0, "holy": 0.8}
_SWEARS = {**PROFANITY, **_EXCLAIM}
# Hype words. "oh my god"/"omg", "yes" and "what" were lowered a step in #1071: the most
# frequent hype phrases of a 3 h stream (36, 47 and 175 times), mostly said flat, which at
# 1.2 / 0.5 / 0.3 filled the speech signal of a quarter of its moments. The rare, explicit ones
# ("let's go", "no way", "insane") keep their weight.
_HYPE = {
    "let's go": 1.5,
    "lets go": 1.5,
    "no way": 1.2,
    "oh my god": 1.0,
    "omg": 0.8,
    "wow": 0.8,
    "yes": 0.4,
    "insane": 1.0,
    "what": 0.2,
    "oh no": 0.8,
}
LAUGHTER = {
    "haha*": 1.0,
    "hah*": 0.8,
    "hehe*": 0.8,
    "lol": 0.8,
    "lmao*": 1.0,
    "dying": 0.6,
    "i'm dead": 0.8,
}


@dataclass(frozen=True)
class Style:
    """Weights and cut rules for one kind of video.

    Attributes:
        name: Preset name.
        weights: Weight per feature (registered in :mod:`cutpoint.features`;
            generic styles: loudness, speech, laughter, scene, continuity); the
            combined score is their weighted sum, normalised to 0-100 over the
            features this install can compute. ``continuity`` is the fraction
            of time someone is talking.
        vision_weight: The most a vision model rating can raise or lower a
            candidate's score, as a fraction, when vision is requested
            (``--vision``; opt-in for every style): 0.3 means +30% at 10/10,
            -30% at 0/10 and no change at 5/10.
        pre_roll: Seconds of context kept before a peak.
        post_roll: Seconds kept after a peak.
        min_len: Minimum clip length in seconds.
        max_len: Maximum clip length in seconds.
        target_total: Suggested total highlight duration in seconds.
        merge_gap: Candidates closer than this (seconds) are merged.
        keywords: Phrase -> weight for the speech/excitement signal.
        snap_sentences: Snap boundaries to sentence/pause ends (long-form)
            instead of only avoiding mid-word cuts.
        default_order: Default ``cutpoint clips`` playback order.
        keyword_cap: If set, the summed keyword strength around any moment is
            capped at this value (strongest hit counts fully, the rest at 30%),
            so constant chatter cannot outrank one real exclamation.
        profanity_alone: If False, ``PROFANITY`` hits only count when a
            non-profane keyword, laughter or a loudness spike is within a few
            seconds, and they are never used as a clip label.
        repeat_damping: Each keyword hit counts less the more often its phrase is
            said in the source (:mod:`cutpoint.repeats`, #1071): a speaker's filler
            fades, a rare exclamation keeps its weight. Laughter is never damped.
        delivery_cue: Non-profane keyword hits count fully only with a delivery cue
            nearby (laughter, another strong keyword, a loudness jump), else at
            :data:`cutpoint.analyze.DELIVERY_FLAT` of their weight (#1071). Off for
            styles where calm talk is the content (``funny``, ``commentary``).
        smart_tail: Extend clips that end on speech past the last word until
            the audio (laughter, reaction, game sounds) settles; see
            ``cutpoint.tail``.
        tail_min: Guaranteed tail (s) after the last word of a speech-ended
            clip, unless an unrelated sentence starts sooner.
        tail_max: Maximum extension (s) after the last word.
        tail_settle: Seconds the level must stay near the local baseline for
            the reaction to count as over.
        speech_aware: Move clip boundaries that fall mid-utterance to the
            utterance's start/end (see ``cutpoint.boundaries``).
        speech_max_extend: Maximum seconds a speech-aware end moves later.
        speech_max_lead: Maximum seconds a speech-aware start moves earlier.
        kind: ``"generic"`` (loudness/speech/laughter/scene/continuity signals)
            or ``"action-cam"`` (telemetry + audio + VLM features, see
            :mod:`cutpoint.actioncam`; ``weights`` then name its features).
        use_scenes: Run scene detection by default (pointless on single-take
            action-cam clips, and the 4K proxy decode is the slowest step).
        learned: Fit metadata for presets loaded from the styles folder.
        mask_friends: Action-cam only: the lift/stop mask. True = hard (no clips on lifts
            or stops; friends in view do not lift it); False = soft: nothing is forbidden
            and the ``stopped`` feature weight decides. A style file may give a number:
            above 0 is True, 0 or less False (:func:`mask_flag`).
        open_list: The candidate list ends when moments stop qualifying (a stricter floor
            past :func:`cutpoint.analyze.usual_count` candidates), not at that count. Learned
            presets follow their base.
        must_include_crash: Crashes in ``crashes.json`` (``cutpoint crashes``, or the
            crash step of ``analyze``) with at least this confidence (0-1) become
            must-include moments, with their approach, aftermath and reaction, whatever
            the weights say (they replace the moments they overlap and rank first); 0 =
            off. Weaker crashes above the floor (:func:`cutpoint.crash.crash_floor`) are
            ranked like any moment (``crash_moments.add_crash_candidates``; action-cam: its
            ``wipeout`` feature). 0.6 for every style; learned presets may set
            ``"must_include_crash"``.
        file_hash: :func:`content_hash` of the style file a user style was loaded from
            (None for built-ins); see :func:`style_hash`.
    """

    name: str
    weights: dict[str, float]
    vision_weight: float
    pre_roll: float
    post_roll: float
    min_len: float
    max_len: float
    target_total: float
    merge_gap: float
    keywords: dict[str, float] = field(default_factory=dict)
    snap_sentences: bool = False
    default_order: str = "story"
    keyword_cap: float | None = None
    profanity_alone: bool = True
    repeat_damping: bool = True
    delivery_cue: bool = False
    smart_tail: bool = True
    tail_min: float = 1.5
    tail_max: float = 5.0
    tail_settle: float = 0.8
    speech_aware: bool = True
    speech_max_extend: float = 8.0
    speech_max_lead: float = 5.0
    kind: str = "generic"
    use_scenes: bool = True
    learned: dict | None = None
    mask_friends: bool = True
    must_include_crash: float = 0.6
    open_list: bool = False
    file_hash: str | None = None

    @property
    def base(self) -> str:
        """Built-in preset this style derives from (itself for built-ins)."""
        return (self.learned or {}).get("base", self.name)


_ACTION_CAM_KEYWORDS = {
    **_HYPE,
    "woo*": 1.0,
    "yew": 1.0,
    "send it": 1.2,
    "sick": 0.8,
    "whoa": 1.0,
    "nice": 0.4,
    "yeah": 0.3,
    "dude": 0.4,
    "powder": 0.8,
    "pow": 0.6,
    "fell": 0.8,
    "crash*": 1.0,
    "wipe*": 1.0,
    "jump": 0.6,
    "air": 0.4,
}

# The telemetry-driven action-cam style (and its ``kind``).
ACTION_CAM = "action-cam"
ACTION_STYLES = ("action", "sport", ACTION_CAM)  # keyframes: CLIP; crash detection
# ``--style auto`` (analyze, edit; their default): the style follows the detected footage
# category (:mod:`cutpoint.category`). A reserved name: a learned ``auto.json`` is ignored.
AUTO = "auto"
HYPE, FUNNY = "hype", "funny"  # emphasis: analyze is hype, edit --kind funny-moments funny
# The category whose style --style auto uses when the detection is ambiguous, in analyze and
# edit (#896): everyday footage's, not gaming's (kill feeds and loudness), unless the best
# guess is one of AUTO_GUESSED (gameplay: some HUD evidence), whose own style is used then.
AUTO_FALLBACK = "general"
AUTO_GUESSED = ("gameplay",)
# The style of each footage category per emphasis (analyze: hype; edit --kind
# funny-moments: funny). sport is never chosen automatically.
AUTO_STYLES: dict[str, dict[str, str]] = {
    "gameplay": {"hype": "gaming", "funny": "funny"},
    "action-cam": {"hype": ACTION_CAM, "funny": "funny"},
    "talk": {"hype": "commentary", "funny": "funny"},
    "action": {"hype": "action", "funny": "funny"},
    "general": {"hype": "action", "funny": "funny"},
}


@dataclass(frozen=True)
class AutoRequest:
    """``--style auto``: the style is detected (see :func:`resolve_auto`).

    Attributes:
        emphasis: ``hype`` or ``funny``.
        must_include_crash: ``analyze --must-include-crash``, set on the style chosen.
    """

    emphasis: str
    must_include_crash: float | None = None

    def style(self, name: str) -> Style:
        """The chosen style ``name``, with :attr:`must_include_crash` when given."""
        style = get_style(name)
        if self.must_include_crash is not None:
            style = replace(style, must_include_crash=self.must_include_crash)
        return style


def resolve_auto(category: str, emphasis: str) -> str:
    """The style name for a footage ``category`` (:data:`cutpoint.category.CATEGORIES`) and
    ``emphasis`` (``hype`` or ``funny``)."""
    return AUTO_STYLES[category][emphasis]


def auto_fallback_category(guess: str | None = None) -> str:
    """The category whose style an ambiguous detection uses: its best ``guess`` when that is
    one of :data:`AUTO_GUESSED`, else :data:`AUTO_FALLBACK`."""
    return guess if guess in AUTO_GUESSED else AUTO_FALLBACK


def auto_fallback(emphasis: str, guess: str | None = None) -> str:
    """The style ``--style auto`` uses for ``emphasis`` when the detection is ambiguous: the
    style of its best ``guess`` (the category it leans to) when that is one of
    :data:`AUTO_GUESSED`, else of the :data:`AUTO_FALLBACK` category."""
    return resolve_auto(auto_fallback_category(guess), emphasis)


def project_kind(hl: dict) -> str | None:
    """``style_kind`` of a highlights.json."""
    return hl.get("style_kind")


def recorded_name(hl: Mapping[str, Any]) -> str | None:
    """The style name the analysis ``hl`` (a highlights.json object) records: its ``style``;
    in a file without one, the built-in ``style_base`` it records, else the built-in style its
    ``detection`` chose; None when it records none (see :func:`style_name`)."""
    if hl.get("style"):
        return str(hl["style"])
    det = hl.get("detection")
    for name in (hl.get("style_base"), det.get("style") if isinstance(det, dict) else None):
        if isinstance(name, str) and name in STYLES:
            return name
    return None


def style_name(hl: Mapping[str, Any]) -> str:
    """The style name of the analysis ``hl`` (:func:`recorded_name`); for a file that records
    none, the style ``--style auto`` uses for unclear footage (:func:`auto_fallback`), not
    ``gaming`` (#1002)."""
    return recorded_name(hl) or auto_fallback("hype")


STYLES: dict[str, Style] = {
    "gaming": Style(
        name="gaming",
        weights={"loudness": 0.45, "speech": 0.35, "laughter": 0.15, "scene": 0.05},
        vision_weight=0.35,
        pre_roll=3.5,
        post_roll=2.5,
        min_len=4.0,
        max_len=12.0,
        target_total=90.0,
        merge_gap=3.0,
        keyword_cap=1.5,
        profanity_alone=False,
        delivery_cue=True,
        open_list=True,
        keywords={
            **_HYPE,
            **_SWEARS,
            "clutch": 1.5,
            "ace": 1.2,
            "headshot": 1.0,
            "one tap": 1.0,
            "nice": 0.6,
            "dude": 0.4,
            "bro": 0.4,
            "sick": 0.6,
            "get him": 0.6,
            "he's dead": 0.8,
            "got him": 0.8,
            "kill*": 0.3,
            "help": 0.4,
        },
    ),
    "action": Style(
        name="action",
        weights={"loudness": 0.5, "speech": 0.2, "laughter": 0.1, "scene": 0.2},
        vision_weight=0.45,
        pre_roll=3.0,
        post_roll=3.0,
        min_len=3.0,
        max_len=12.0,
        target_total=60.0,
        merge_gap=2.0,
        keyword_cap=1.5,
        profanity_alone=False,
        delivery_cue=True,
        keywords={**_HYPE, **_SWEARS, "whoa": 1.0, "go": 0.4, "jump": 0.6, "crash": 0.8},
    ),
    "sport": Style(
        name="sport",
        weights={"loudness": 0.5, "speech": 0.3, "laughter": 0.1, "scene": 0.2},
        vision_weight=0.4,
        pre_roll=7.0,
        post_roll=4.0,
        min_len=5.0,
        max_len=20.0,
        target_total=90.0,
        merge_gap=4.0,
        delivery_cue=True,
        keywords={
            **_HYPE,
            "goal": 1.5,
            "score*": 1.0,
            "come on": 1.0,
            "what a": 1.2,
            "unbelievable": 1.2,
            "shot": 0.6,
            "save": 0.8,
            "touchdown": 1.5,
        },
    ),
    "funny": Style(
        name="funny",
        weights={"loudness": 0.3, "speech": 0.25, "laughter": 0.45, "scene": 0.0},
        vision_weight=0.3,
        pre_roll=5.0,
        post_roll=4.0,
        min_len=4.0,
        max_len=20.0,
        target_total=60.0,
        merge_gap=3.0,
        tail_min=1.8,
        tail_max=6.0,
        keywords={
            **_HYPE,
            **_SWEARS,
            "bro": 0.6,
            "dude": 0.6,
            "why": 0.5,
            "stop": 0.6,
            "i can't": 0.8,
            "what the": 0.8,
            "no no no": 1.0,
        },
    ),
    "commentary": Style(
        name="commentary",
        weights={
            "continuity": 0.45,
            "loudness": 0.3,
            "speech": 0.15,
            "laughter": 0.1,
            "scene": 0.0,
        },
        vision_weight=0.2,
        pre_roll=15.0,
        post_roll=15.0,
        min_len=20.0,
        max_len=120.0,
        target_total=750.0,
        merge_gap=8.0,
        keywords={
            **_HYPE,
            **_SWEARS,
            "clutch": 1.2,
            "ace": 1.0,
            "watch this": 1.0,
            "look at": 0.6,
            "the thing is": 0.5,
            "basically": 0.3,
        },
        snap_sentences=True,
        default_order="chronological",
        tail_min=0.8,
        tail_max=3.0,
        tail_settle=0.8,
    ),
    ACTION_CAM: Style(
        name=ACTION_CAM,
        kind=ACTION_CAM,
        # Feature weights (cutpoint.actioncam): telemetry, VLM tags, audio events,
        # and the voice / visual layers (beauty replaces the VLM scenic tag,
        # wind-gated voice_laughter takes half of the PANNs-event social weight).
        weights={
            "airtime": 0.25,
            "crash": 0.20,
            "vlm": 0.20,
            "speed": 0.15,
            "social": 0.05,
            "voice_laughter": 0.05,
            "carve": 0.05,
            "scenic": 0.0,
            "beauty": 0.05,
            "speech": 0.02,
            "faces": 0.0,
            "stopped": 0.0,
            "short_clip": 0.0,
            "people": 0.0,
            "group": 0.0,
            "voice": 0.0,
        },
        vision_weight=0.2,
        pre_roll=3.0,
        post_roll=3.0,
        min_len=2.0,
        max_len=10.0,
        target_total=150.0,
        merge_gap=1.0,
        keyword_cap=1.5,
        profanity_alone=False,
        delivery_cue=True,
        keywords=_ACTION_CAM_KEYWORDS,
        use_scenes=False,
        tail_min=1.0,
        tail_max=3.0,
        must_include_crash=0.6,
    ),
}


def unknown_weights(weights: dict[str, float]) -> list[str]:
    """The names in ``weights`` that are not registered ``grid`` features
    (:mod:`cutpoint.features`; a bonus feature is not a weight), in their order."""
    grid = set(features.names("grid"))
    return [k for k in weights if k not in grid]


def validate(name: str, weights: dict[str, float]) -> None:
    """Check that every weight of the style ``name`` names a registered grid feature
    (:mod:`cutpoint.features`).

    Raises:
        ValueError: Naming the unknown features.
    """
    bad = unknown_weights(weights)
    if bad:
        raise ValueError(
            f"{name}: unknown feature{'s' if len(bad) > 1 else ''} "
            f"{', '.join(map(repr, bad))} in its weights; known: "
            f"{', '.join(features.names('grid'))}"
        )


for _style in STYLES.values():
    validate(_style.name, _style.weights)


@state.register_cache
@functools.cache
def _warn_reserved(path: str) -> None:
    logger.warning("%s ignored: %r is reserved for --style %s", path, AUTO, AUTO)


def learned_styles() -> dict[str, Path]:
    """Learned presets in ``<CUTPOINT_HOME>/styles/*.json`` (name -> file); an ``auto.json``
    is left out with a warning (:data:`AUTO` is reserved)."""
    folder = paths.styles_dir()
    if not folder.is_dir():
        return {}
    found = {p.stem: p for p in sorted(folder.glob("*.json"))}
    if AUTO in found:
        _warn_reserved(str(found.pop(AUTO)))
    return found


def style_names() -> list[str]:
    """Built-in and learned preset names (for ``--style`` choices)."""
    return sorted(STYLES) + [n for n in learned_styles() if n not in STYLES]


def own_weights(data: dict) -> dict[str, float]:
    """The weights a style file sets itself (``data["weights"]``), as :func:`load_learned`
    layers them over its base's."""
    return {k: float(v) for k, v in data.get("weights", {}).items()}


def mask_flag(value: bool | float) -> bool:
    """A style file's ``mask_friends`` as the hard-mask flag: a boolean as it is, a number
    above 0 True, 0 or less False."""
    return value if isinstance(value, bool) else value > 0


def load_learned(path: Path) -> Style:
    """Build a style from a style file in the styles folder.

    The file is checked strictly (:func:`cutpoint.stylefiles.check`): any problem, such as a
    file of an older Cutpoint without ``"schema"`` or with an old feature name, makes the
    style unusable.

    Raises:
        ValueError: If the file is unreadable or fails its check (naming the file and every
            problem, with what to write instead).
    """
    from cutpoint import stylefiles  # noqa: PLC0415 - it imports this module

    data = cache.load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Cannot read learned style {path} (missing or invalid JSON)")
    problems = stylefiles.check(data, path.stem).problems
    if problems:
        raise ValueError(f"{path} is not a valid style file: {'; '.join(problems)}")
    base = STYLES[data["base"]]
    return replace(
        base,
        name=data["name"],
        weights={**base.weights, **own_weights(data)},
        mask_friends=mask_flag(data.get("mask_friends", base.mask_friends)),
        must_include_crash=float(data.get("must_include_crash", base.must_include_crash)),
        learned={k: v for k, v in data.items() if k != "weights"},
        file_hash=content_hash(data),
    )


def content_hash(data: object) -> str:
    """The first 12 hex digits of the SHA-256 of ``data`` as canonical JSON: sorted keys,
    separators ``(",", ":")``, ASCII escapes (``json.dumps`` defaults otherwise)."""
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def style_hash(style: Style) -> str:
    """The ``settings.style_hash`` an analysis records for ``style``.

    A user style: :func:`content_hash` of its file's whole JSON object as read,
    so any edit to the file changes it. A built-in style: :func:`content_hash`
    of ``{"name", "base", "weights", "mask_friends", "must_include_crash"}`` from its
    definition in :data:`STYLES` (``base`` is its own name), so it changes only when Cutpoint
    changes the style's weights or those overrides, not with a run's
    ``--must-include-crash``.
    """
    if style.file_hash is not None:
        return style.file_hash
    s = STYLES.get(style.name, style)
    return content_hash(
        {
            "name": s.name,
            "base": s.base,
            "weights": s.weights,
            "mask_friends": s.mask_friends,
            "must_include_crash": s.must_include_crash,
        }
    )


def get_style(name: str) -> Style:
    """Return the style preset ``name`` (built-in or ``<styles>/<name>.json``).

    Raises:
        ArgumentError: If the style is unknown (a ``ValueError``; ``--json`` reports
            ``bad_args``).
        ValueError: If the style is
            :data:`AUTO` (resolved by the caller, see :func:`resolve_auto`).
    """
    if name == AUTO:
        raise ValueError(f"{AUTO!r} detects a style from the footage; it is not a style itself")
    if name in STYLES:
        return STYLES[name]
    learned = learned_styles()
    if name in learned:
        return load_learned(learned[name])
    raise ArgumentError(f"Unknown style {name!r}; choose from {style_names()}")


def style_and_base(name: str | None, recorded: object = None) -> tuple[str, ...]:
    """The project style's name and, for a learned style, its base (just the name
    when the style is unknown or its file is missing).

    Args:
        name: The project style's name.
        recorded: The ``style_base`` of ``highlights.json``, used first when it names a
            built-in style, so a deleted learned style keeps its base; anything else (no
            field in an older file, an unknown name) leaves the style library to answer.
    """
    if not name:
        return ()
    if isinstance(recorded, str) and recorded in STYLES:
        base = recorded
    else:
        try:
            base = get_style(name).base
        except ValueError:
            return (name,)
    return (name,) if base == name else (name, base)


def analysis_names(hl: dict) -> tuple[str, ...]:
    """:func:`style_and_base` of the analysis ``hl``: its style, for a file without ``style``
    the fallback of :func:`cutpoint.styles.style_name` (never ``gaming`` by default)."""
    return style_and_base(style_name(hl), hl.get("style_base"))


def recorded_style(hl: dict, level: int = logging.INFO) -> Style:
    """The style of the analysis ``hl`` (a highlights.json object) from the style library.

    The file wins: a style no longer in the library (a deleted user style) degrades to the
    built-in ``style_base`` the file records, with a log line at ``level`` naming both.

    Raises:
        ValueError: If the style is not in the library and the file records no built-in
            base (an older file, or an unknown name), or the style's file is there but
            cannot be used (:func:`cutpoint.styles.load_learned`).
    """
    name = hl.get("style") or ""
    try:
        return get_style(name)
    except ValueError:
        if name in learned_styles():  # there but unusable (broken file): its own error
            raise
        base = hl.get("style_base")
        if not isinstance(base, str) or base not in STYLES:
            raise ValueError(
                f"The style {name!r} of this analysis is not in the style library (deleted?); "
                "run 'cutpoint analyze' again with another --style"
            ) from None
    logger.log(
        level, "Style %r is not in the style library (deleted?); using its base %r", name, base
    )
    return STYLES[base]


def analysis_style(hl: dict, level: int = logging.INFO) -> Style:
    """The style of the analysis ``hl`` (a highlights.json object, ``{}`` for none): its
    :func:`recorded_style`; for a file without ``style``, the built-in style
    :func:`cutpoint.styles.style_name` falls back to (never ``gaming`` by default).

    Raises:
        ValueError: As :func:`recorded_style`, for a recorded style that cannot be used.
    """
    if hl.get("style"):
        return recorded_style(hl, level)
    return STYLES[style_name(hl)]
