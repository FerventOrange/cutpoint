"""Layer 2: describe candidate windows with the vision model of ``analyze --vision``.

For each window (default 15 s) one request carries:
    * 12-16 frames sampled evenly, :data:`FRAME_HEIGHT` px high, each labelled with its
      timestamp,
    * the Whisper transcript excerpt and layer-1 detector hints (detected sounds
      such as laughter, HUD text, telemetry) as text, in place of the audio,
and asks for strict JSON (enforced with the response JSON schema).

The request goes through :class:`cutpoint.vision.VisionRater`: the local Ollama
model (default qwen3.5:9b) or, after consent, the hosted provider of the Models
tab's Vision role.

Window selection merges three seed sources: highlights.json candidates,
layer-1 audio events (laughter/scream/cheer) and OCR events (kills, banners).
Windows extend ``pre_s`` before and ``post_s`` after a seed, overlapping
windows are merged up to :data:`MAX_LEN_S` (a forced ``--window-at`` window never is), and the
best ``max_windows`` are kept.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import math
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutpoint import cache
from cutpoint.config import source_path
from cutpoint.errors import FFmpegError
from cutpoint.events.audio_events import CHEERING, LAUGHTER, REACTION_GROUPS, SCREAM
from cutpoint.events.common import Source, layer_cache_path, transcript_excerpt
from cutpoint.events.eventtypes import BANNER_SEED, BANNER_SEEDS, EventType, first_match
from cutpoint.events.regions import HudPreset, is_installed_path, load_preset
from cutpoint.ffmpeg_utils import grab_images
from cutpoint.utils import clock, context_block, context_hash, json_object, slugify
from cutpoint.vision import RATING_SEED, VisionRater

if TYPE_CHECKING:
    from cutpoint.activity import Prompts

logger = logging.getLogger(__name__)

# Frame height sent to the vision model: a 16:9 frame of about IMAGE_MAX_TOKENS tokens
# (Qwen3.5 / Qwen3-VL: one token per 32x32 pixels), so 16 frames fit the 16k context
# (16 frames at 720p, about 920 tokens each, do not).
IMAGE_MAX_TOKENS = 640
FRAME_HEIGHT = int(32 * math.sqrt(IMAGE_MAX_TOKENS * 9 / 16)) // 2 * 2  # 606


class VlmRequestError(RuntimeError):
    """The shared vision client gave no usable reply (the reason is logged)."""


# Version of the generic prompt. 6 added the neutral variant (#596), whose combat variant
# kept the text of 5 byte for byte (``COMBAT_PROMPT_VERSION``). 7 (combat) and 8 (neutral):
# the prompts no longer ask the model to listen to audio it is never sent, but to use the
# transcript and detector hints for laughter and tone (#1085 A164). The two never share a
# number, so a source's windows are never read under the other variant.
# Combat 9 (not 8, the neutral number): the combat hype line names no game screens (#1222).
# Combat 10: death screens score 0-1, and a non-play screen's events stay 0-1 whatever kills
# the hints list (NON_PLAY_COMBAT, #1739).
# Neutral 9: the reply says whether the window shows live play too (LIVE_PLAY_NEUTRAL, #1795),
# for gameplay sources (``GamePrompt.play``).
# No-play 10 (not 8, the old key, nor 9, the gameplay neutral number): footage that is not
# gameplay is no longer called a video game; its intro and rubric say "recording" and "the
# people" (DESCRIBE_FOOTAGE, HYPE_FOOTAGE, #1796).
PROMPT_VERSION = 9
NO_PLAY_PROMPT_VERSION = 10
# Combat 11: the reply says whether the window shows live play (``live_play``), and the events
# of a window that does not are clamped to hype 1 in code (:func:`clamp_non_play`, #1739).
COMBAT_PROMPT_VERSION = 11
# The generic version the action-cam caches were keyed with; the action-cam text itself
# is versioned by ``ACTION_CAM_PROMPT_VERSION``, so a generic change does not re-key them.
ACTION_CAM_BASE_PROMPT = 5

MAX_EVENTS = 10  # events read of one window's reply (a provider may not hold maxItems, #1733)
# Property order matters: structured output emits keys in this order, so the
# model describes the events before it commits to the scores.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "maxItems": MAX_EVENTS,
            "items": {
                "type": "object",
                "properties": {
                    "t": {"type": "number"},
                    "what": {"type": "string"},
                    "funny": {"type": "integer"},
                    "hype": {"type": "integer"},
                },
                "required": ["t", "what", "funny", "hype"],
            },
        },
        "summary": {"type": "string"},
        "funny_score": {"type": "integer"},
        "highlight_score": {"type": "integer"},
        "label": {"type": "string"},
    },
    "required": ["events", "summary", "funny_score", "highlight_score", "label"],
}
# The gameplay prompts' replies (combat, and neutral for gameplay sources) add ``live_play`` after the summary, once the model
# has described the window: false clamps its events' hype in code (:func:`clamp_non_play`,
# #1739, #1795). The model names a non-play screen right in its summary but still rates talk
# or kills over it as play. The action-cam reply (``RESPONSE_SCHEMA_ACTION_CAM``) has none.
_SCHEMA_PROPS = RESPONSE_SCHEMA["properties"]


def _with_live_play() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "events": _SCHEMA_PROPS["events"],
            "summary": _SCHEMA_PROPS["summary"],
            "live_play": {"type": "boolean"},
            "funny_score": _SCHEMA_PROPS["funny_score"],
            "highlight_score": _SCHEMA_PROPS["highlight_score"],
            "label": _SCHEMA_PROPS["label"],
        },
        "required": [*RESPONSE_SCHEMA["required"], "live_play"],
    }


RESPONSE_SCHEMA_PLAY: dict[str, Any] = _with_live_play()

# Action-cam (``style_kind == "action-cam"``): per-window tag strengths for the action-cam
# scorer (cutpoint.actioncam). The tag keys are stored (events.json, the VLM cache) and read by
# name, so they are the same for every activity; the profile's ``vlm`` section words them.
# The wording comes from the project's activity profile (``generic``'s without one); its
# hash (``aw``) is part of the cache key, so windows are described again for another wording.
# No scorer reads ``crash_fall``, ``fast_open`` or ``trees`` (cutpoint.actioncam reads the
# others): they are for the AI Chat's vocabulary only (cutpoint.assistant.context, .pacing).
ACTION_CAM_PROMPT_VERSION = 2  # 2: no "listen" to audio that is never sent (#1085 A164)
ACTION_CAM_TAGS = (
    "jump_air",
    "landing",
    "crash_fall",
    "spray",
    "fast_open",
    "trees",
    "scenic_vista",
    "friends_faces",
    "transit",
    "standing_talking",
    "indoor_break",
)
RESPONSE_SCHEMA_ACTION_CAM: dict[str, Any] = {
    "type": "object",
    "properties": {
        **RESPONSE_SCHEMA["properties"],
        "tags": {
            "type": "object",
            "properties": {t: {"type": "integer"} for t in ACTION_CAM_TAGS},
            "required": list(ACTION_CAM_TAGS),
        },
    },
    "required": [*RESPONSE_SCHEMA["required"], "tags"],
}
# Move "tags" before the scores so the model looks before it rates.
RESPONSE_SCHEMA_ACTION_CAM["properties"] = {
    k: RESPONSE_SCHEMA_ACTION_CAM["properties"][k]
    for k in ("events", "summary", "tags", "funny_score", "highlight_score", "label")
}


@dataclass(frozen=True)
class ActionCamWording:
    """The activity wording of the action-cam window prompt: the profile's ``vlm`` strings
    (:data:`cutpoint.activity.VLM_KEYS`) and tag descriptions, the floor's where it has none
    (:attr:`cutpoint.activity.Prompts.vlm`). A tag without a description is listed bare."""

    vlm: tuple[tuple[str, str], ...]
    tags: tuple[tuple[str, str], ...]

    def text(self, key: str) -> str:
        return dict(self.vlm).get(key, "")

    def tag_help(self) -> str:
        """The tag rubric line."""
        desc = dict(self.tags)
        items = [f"{t} ({desc[t]})" if desc.get(t) else t for t in ACTION_CAM_TAGS]
        return (
            "Tags (integers 0-10, how clearly each is present in this window; 0 = absent): "
            + ", ".join(items)
            + ".\n"
        )

    def key(self) -> str:
        """Cache-key part: a short hash of the wording."""
        return cache.params_hash([self.vlm, self.tags], 8)


def action_cam_wording(prompts: Prompts) -> ActionCamWording:
    """The :class:`ActionCamWording` of an activity prompt set."""
    return ActionCamWording(prompts.vlm, prompts.vlm_tags)


def default_wording() -> ActionCamWording:
    """The wording without a project profile: the default (``generic``) activity's."""
    from cutpoint.activity import default_prompts  # noqa: PLC0415  (activity imports us)

    return action_cam_wording(default_prompts())


# The generic prompt has two variants: the combat one for footage with kills (OCR kill
# events, or a preset with kill words) and a neutral one for every other game, so the
# model does not invent kills or enemies in a game without combat (#596).
HYPE_COMBAT = (
    "  hype: 0-1 waiting or ordinary travel, menus, loading, loadout or spawn "
    "select, death screens, scoreboard, replays (including kill replays); 3-4 a single "
    "ordinary kill; 6-7 a "
    "multi-kill, a big explosion, a close call, a match win; 8-10 several "
    "kills in quick succession, a spectacular kill or a spectacular death.\n"
)
# After the hype line of the combat prompt (also a preset's own): the kill feed and the hints
# go on listing kills while the player sees a menu or a death screen, and those kills are not
# the player's live play; talk over such a screen (from the transcript block) is not combat
# either (#1739).
NON_PLAY_COMBAT = (
    "  While a menu, loadout or spawn select, death screen, full-screen scoreboard or replay "
    "replaces the live view, every event there has hype 0-1, even when the hints or the HUD "
    "list kills or people talk (talk there can still raise funny); a score bar or kill feed "
    "over live play is not such a screen.\n"
)
# The reply's ``live_play`` (RESPONSE_SCHEMA_PLAY), after the rubric (#1739, #1795).
_LIVE_PLAY = (
    "live_play: true when the frames mostly show the player's own live view of play; false "
    "when they mostly show a menu, loadout or spawn select, "
)
LIVE_PLAY_COMBAT = (
    _LIVE_PLAY
    + "a death or spectator view, a vote or map screen, a full-screen scoreboard or a replay.\n"
)
# the neutral prompt names no combat words (test_neutral_prompt_has_no_combat_words)
LIVE_PLAY_NEUTRAL = (
    _LIVE_PLAY
    + "a game-over or spectator view, a vote or map screen, a loading screen, a scoreboard, "
    "a replay or a cutscene.\n"
)
HYPE_NEUTRAL = (
    "  hype: 0-1 menus, loading, waiting, standing around or ordinary travel, "
    "scoreboards, replays; 3-4 an ordinary action or a small success; 6-7 a close "
    "call or narrow escape, a big success or a big fail, good teamwork, a level or "
    "match won; 8-10 a spectacular moment: a dramatic rescue, a huge fail, a "
    "nail-biting finish, something everyone reacts to loudly.\n"
)
HYPE_FOOTAGE = (
    "  hype: 0-1 nothing happening, setup, waiting, standing around, ordinary travel, "
    "replays; 3-4 an ordinary action or a small success; 6-7 a close call or narrow "
    "escape, a big success or a big fail, good teamwork, a goal reached or a contest won; "
    "8-10 a spectacular moment: a dramatic rescue, a huge fail, a nail-biting finish, "
    "something everyone reacts to loudly.\n"
)
DESCRIBE_COMBAT = (
    "Describe what actually happens in this window, in time order: what the "
    "player does, kills and deaths (who kills whom, with what), teamkills, round "
    "results, and how the friends react (laughing, shouting, banter, jokes). "
    "Do not list transcript lines one by one: summarise a conversation as ONE "
    "event and spend the other events on actions and reactions. Connect the "
    "talk to the action: if a conversation is followed by a kill, a death, a "
    "round win or laughter, say so explicitly ('after the argument, the player "
    "gets a kill and the team laughs'). Look at the frames for weapons, kills "
    "and deaths, and use the transcript and detector hints for laughter and tone. "
)
DESCRIBE_NEUTRAL = (
    "Describe what actually happens in this window, in time order: what the "
    "player and the people with them do (goals reached, successes and fails, close "
    "calls, mistakes, teamwork), and how the friends react (laughing, shouting, "
    "banter, jokes). "
    "Do not list transcript lines one by one: summarise a conversation as ONE "
    "event and spend the other events on actions and reactions. Connect the "
    "talk to the action: if a conversation is followed by a success, a fail, a "
    "close call or laughter, say so explicitly ('after the argument, the player "
    "messes up and the team laughs'). Describe only what the frames show and the "
    "transcript says; do not add actions you cannot see or read. Use the transcript "
    "and detector hints for laughter and tone. "
)
DESCRIBE_FOOTAGE = (
    "Describe what actually happens in this window, in time order: what the "
    "people in the footage do (goals reached, successes and fails, close "
    "calls, mistakes, teamwork), and how the people react (laughing, shouting, "
    "banter, jokes). "
    "Do not list transcript lines one by one: summarise a conversation as ONE "
    "event and spend the other events on actions and reactions. Connect the "
    "talk to the action: if a conversation is followed by a success, a fail, a "
    "close call or laughter, say so explicitly ('after the argument, someone "
    "messes up and everyone laughs'). Describe only what the frames show and the "
    "transcript says; do not add actions you cannot see or read. Use the transcript "
    "and detector hints for laughter and tone. "
)
FUNNY_COMBAT = (
    "  funny: 0-1 no joke; 3-4 light banter; 6-7 a clear joke or people "
    "laughing; 8-10 everyone laughing hard, an absurd mistake, a teamkill "
    "followed by laughter.\n"
)
FUNNY_NEUTRAL = (
    "  funny: 0-1 no joke; 3-4 light banter; 6-7 a clear joke or people "
    "laughing; 8-10 everyone laughing hard, an absurd mistake, a fail "
    "followed by laughter.\n"
)
KILL_TYPES = ("kill", "multikill")


def has_kills(preset: HudPreset | None, events: list[dict[str, Any]]) -> bool:
    """Whether a source's game has combat: its preset lists kill words, or the OCR
    layer found kills in it (``events``: the source's layer-1 events)."""
    if preset is not None and preset.feed.get("kill_words"):
        return True
    return any(ev.get("kind") == "ocr" and ev.get("type") in KILL_TYPES for ev in events)


@dataclass(frozen=True)
class GamePrompt:
    """Game-specific parts of the VLM prompt (from the HUD preset).

    Attributes:
        name: Game name ("My Game", "video game").
        view: Camera view ("first-person"; empty: not mentioned).
        hype: The hype rubric line.
        combat: The footage has kills (see :func:`has_kills`): the prompt asks about
            kills and deaths; else it describes hype in neutral terms.
        play: The source is gameplay: the reply says whether a window shows live play and
            the events of one that does not are clamped (:func:`clamp_non_play`). Always
            true with ``combat``; any other footage gets the footage-neutral prompt (``HYPE_FOOTAGE`` and the like, no
            game words) without it.
        custom: A project preset (not an installed user one) gives a
            prompt (name, view, hype) that differs from the reference prompt of its
            game key (the installed preset's, else the derived default), so the VLM
            cache key includes the prompt text. Event type seeds do not count: they
            only change window selection.
    """

    name: str = "video game"
    view: str = ""
    hype: str = HYPE_NEUTRAL
    combat: bool = False
    custom: bool = False
    play: bool = True

    def key(self) -> str:
        """Short hash of the prompt fields (VLM cache key ``gp``)."""
        text = json.dumps([self.name, self.view, self.hype])
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def _prompt_of(name: str, preset: HudPreset | None, combat: bool, play: bool = True) -> GamePrompt:
    """Prompt fields of ``preset`` (``name``: the derived game name); a ``hype`` line
    is normalised to two leading spaces and one trailing newline."""
    default = HYPE_COMBAT if combat else HYPE_NEUTRAL if play else HYPE_FOOTAGE
    if preset is None:
        return GamePrompt(name, hype=default, combat=combat, play=play or combat)
    hype = preset.hype.strip()
    return GamePrompt(
        name=preset.title or name,
        view=preset.view,
        hype=f"  {hype}\n" if hype else default,
        combat=combat,
        play=play or combat,
    )


def game_prompt(
    game: str | None, preset: HudPreset | None, combat: bool = False, play: bool = True
) -> GamePrompt:
    """The prompt fields for ``game``: the preset's ``title``/``view``/``hype``, else
    the game key as a name ("some-game" -> "Some Game") and the generic rubric
    (the combat one when ``combat``, see :func:`has_kills`; else the neutral one); ``play``:
    the source is gameplay (see :attr:`GamePrompt.play`; combat is always).

    ``custom`` is set for a project preset whose prompt differs from the
    reference: the installed (user) preset of the same game key,
    else the derived default.
    Presets without prompt fields (e.g. written by discovery) keep their VLM cache keys.
    """
    name = (game or "").replace("-", " ").title() or "video game"
    prompt = _prompt_of(name, preset, combat, play)
    if preset is None or is_installed_path(preset.path):
        return prompt
    ref = _prompt_of(name, load_preset(game), combat, play)
    if prompt == ref:
        return prompt
    return replace(prompt, custom=True)


CAND_POST_S = 10.0  # extend highlights.json candidates past their end
MAX_LEN_S = 36.0  # merged windows longer than this are not merged further
NUM_CTX = 16384  # the context of a window request
MAX_TOKENS = 700  # a compact reply's tokens (Ollama gets twice that, see _ask)


@dataclass
class VlmParams:
    """Parameters for window selection and VLM requests."""

    window_s: float = 15.0
    pre_s: float = 3.0
    post_s: float = 12.0
    # None: auto (resolve_counts): 60, action-cam one per seed + riding coverage, 60-150
    max_windows: int | None = None
    frames: int = 14  # for windows up to 18 s; longer ones get up to 16
    forced: tuple[tuple[str, float, float], ...] = ()  # (name glob, start, end)
    transcript: bool = True
    # action-cam prompt + tags in the project's activity wording (set by the pipeline for
    # action-cam projects; None: the game prompt)
    action_cam: ActionCamWording | None = None
    # action-cam: extra windows over stopped / lift footage. None: auto (resolve_counts),
    # 150 for action-cam, else 0
    max_fill_windows: int | None = None
    # vision model that describes the windows, set by the pipeline
    # ("<provider>@<host>:<model>", "ollama@127.0.0.1:11434:qwen3.5:9b" for an Ollama)
    model: str = ""
    # the user's words about the footage (analyze --context, settings.context; #1068), set by
    # the pipeline: a delimited block in every window prompt. None: prompts and keys as before
    context: str | None = None

    def key(self, prompt: GamePrompt | None = None) -> dict[str, Any]:
        """Parameters that change a window's result (selection params excluded).

        ``prompt`` is the generic version of the text in use: ``ACTION_CAM_BASE_PROMPT``
        for action-cam windows, ``COMBAT_PROMPT_VERSION`` for a combat ``prompt`` (the
        same key as before #596), ``NO_PLAY_PROMPT_VERSION`` for the footage-neutral one of
        a source that is not gameplay, else ``PROMPT_VERSION``. A ``prompt`` from a custom
        project preset adds its hash as ``gp``; an action-cam wording adds its hash as
        ``aw``; the user's ``context`` words add theirs as ``uc`` (only when given).
        """
        cam = self.action_cam
        if cam is not None:
            version = ACTION_CAM_BASE_PROMPT
        elif prompt is not None and prompt.combat:
            version = COMBAT_PROMPT_VERSION
        elif prompt is not None and not prompt.play:
            version = NO_PLAY_PROMPT_VERSION
        else:
            version = PROMPT_VERSION
        wording = cam.key() if cam is not None else ""
        words = context_hash(self.context)
        return {
            "frames": self.frames,
            "h": FRAME_HEIGHT,
            "transcript": self.transcript,
            "hints": True,  # detector hints are always sent; kept so cached windows stay valid
            "prompt": version,
            "model": self.model,
            **({"action_cam": ACTION_CAM_PROMPT_VERSION} if cam is not None else {}),
            **({"aw": wording} if wording else {}),
            **({"gp": prompt.key()} if prompt and prompt.custom else {}),
            **({"uc": words} if words else {}),
        }


@dataclass
class Window:
    """A time window of one source to describe."""

    source: str
    start: float
    end: float
    priority: float
    reasons: list[str]

    @property
    def key(self) -> str:
        """Cache key within a source. :func:`select_windows` snaps the bounds out to whole
        seconds, so a candidate that moves by a fraction of a second keeps its window and
        its cached description (only the source's end stays as it is)."""
        return f"{self.start:.1f}-{self.end:.1f}"


# --------------------------------------------------------------------------- selection

SEED_WEIGHTS = {LAUGHTER: 1.0, SCREAM: 0.7, CHEERING: 0.6}
TELEMETRY_SEEDS = {"crash": 2.0, "airtime": 1.0, "coverage": 0.25}
# Stopped / lift footage (action-cam): described only where no other window exists, so
# the mask exception (friends on the lift, banter at the top) can see it.
GAP_FILL_TYPES = ("stopped/lift",)


DEFAULT_MAX_WINDOWS = 60  # windows described per run (not action-cam)
CAM_FILL_WINDOWS = 150  # action-cam: gap-fill windows over stopped / lift footage
CAM_MIN_WINDOWS, CAM_MAX_WINDOWS = 60, 150  # action-cam auto window count


def resolve_counts(
    params: VlmParams, action_cam: bool, layer1: dict[str, list[dict[str, Any]]]
) -> VlmParams:
    """``params`` with its auto counts (None) resolved, the one place they are: ``max_windows``
    :data:`DEFAULT_MAX_WINDOWS`, for action-cam one per telemetry or laughter, scream or cheer
    seed of ``layer1`` within :data:`CAM_MIN_WINDOWS`-:data:`CAM_MAX_WINDOWS`;
    ``max_fill_windows`` :data:`CAM_FILL_WINDOWS` for action-cam, else 0. A count given stays."""
    if params.max_windows is None:
        n = DEFAULT_MAX_WINDOWS
        if action_cam:
            seeds = sum(
                1
                for evs in layer1.values()
                for e in evs
                if (e.get("kind") == "telemetry" and e.get("type") != "coverage_masked")
                or e.get("label") in REACTION_GROUPS
            )
            n = max(CAM_MIN_WINDOWS, min(CAM_MAX_WINDOWS, seeds))
        params = replace(params, max_windows=n)
    if params.max_fill_windows is None:
        params = replace(params, max_fill_windows=CAM_FILL_WINDOWS if action_cam else 0)
    return params


def _banner_seed(text: str) -> float | None:
    """VLM seed of a banner whose upper-case text is ``text``, from the one banner list
    (:data:`~cutpoint.events.eventtypes.BANNER_SEEDS`): None when the text is a no-seed
    phrase, else the highest seed of the phrases it holds as whole words, else
    :data:`~cutpoint.events.eventtypes.BANNER_SEED`."""
    if BANNER_SEEDS.get(text, 0.0) is None:
        return None
    seeds = [
        v
        for k, v in BANNER_SEEDS.items()
        if v is not None and re.search(rf"(?<![A-Z0-9]){re.escape(k)}(?![A-Z0-9])", text)
    ]
    return max(seeds, default=BANNER_SEED)


def _seed_priority(
    ev: dict[str, Any], types: tuple[EventType, ...] = (), style: tuple[str, ...] = ()
) -> float | None:
    """Priority of a layer-1 event as a window seed (None = not a seed).

    The ``seed`` of the first matching event type in ``types`` comes first, when the type
    applies in the project's ``style`` (its name and base); a boost-only
    type (``nominate`` false) is no seed; otherwise the built-in rule.
    """
    t = first_match(types, ev)
    if t and not t.nominate:
        return None
    if t and t.seed is not None and t.applies(*style):
        return t.seed
    if ev.get("kind") == "audio":
        w = SEED_WEIGHTS.get(ev["label"])
        if w is None or not ev.get("seed", True):
            return None
        return w * (0.5 + min(1.0, ev["confidence"] / 0.3))
    if ev.get("kind") == "ocr":
        typ, text = ev.get("type"), (ev.get("text") or "").upper()
        if typ == "banner":
            return _banner_seed(text)
        if typ == "kill":
            if ev.get("teamkill"):
                return 2.0
            return 1.2 if ev.get("player") else 0.5
        if typ == "multikill":
            return 2.0
    if ev.get("kind") == "telemetry" and ev.get("type") == "coverage_masked":
        return 0.1
    if ev.get("kind") == "telemetry":
        base = TELEMETRY_SEEDS.get(ev.get("type", ""))
        if base is None:
            return None
        return base + (ev.get("strength") or 0) if ev.get("type") == "airtime" else base
    return None


def cached_windows(sources: list[Source], params: VlmParams) -> list[Window]:
    """Windows already described with these parameters (from the per-source cache)."""
    out = []
    for s in sources:
        store = cache.load_json(layer_cache_path(s.cdir, "vlm", params.key())) or {}
        for rec in (store.get("windows") or {}).values():
            out.append(Window(str(s.path), rec["start"], rec["end"], 0.0, ["cached"]))
    return out


def add_incremental(
    prev: list[Window], new: list[Window], min_overlap: float = 0.5
) -> list[Window]:
    """``prev`` plus the windows of ``new`` that ``prev`` does not already cover.

    Action-cam windows are seeded partly by highlights.json candidates, which change
    once VLM tags feed the scorer; reusing described windows keeps reruns
    cheap and only fills footage nobody has looked at yet.
    """
    keep = list(prev)
    for w in new:
        cov = sum(
            max(0.0, min(w.end, p.end) - max(w.start, p.start))
            for p in prev
            if p.source == w.source
        )
        if cov < min_overlap * (w.end - w.start):
            keep.append(w)
    return keep


def select_windows(
    sources: list[Source],
    candidates: list[dict[str, Any]],
    layer1: dict[str, list[dict[str, Any]]],
    params: VlmParams,
    types: dict[str, tuple[EventType, ...]] | None = None,
    quiet: bool = False,
    style: tuple[str, ...] = (),
) -> list[Window]:
    """Build, merge and cap the windows to send to the VLM.

    Args:
        sources: Project sources (for durations).
        candidates: highlights.json candidates.
        layer1: ``{source_path: [layer-1 events]}`` (audio + OCR).
        params: Selection parameters.
        types: ``{source_path: event types}`` (custom seed priorities).
        quiet: Log the window counts at debug level (VLM layer off: only cached
            descriptions are reused).
        style: The project style's name and base (``styles.style_and_base``); an event type
            limited to some styles seeds only in those.
    """
    dur = {str(s.path): s.duration for s in sources}
    raw: list[Window] = []
    for c in candidates:
        src = c["source"]
        if src not in dur:
            continue
        # Candidates come from dialogue/loudness peaks; the payoff (a kill
        # after the banter) often follows, so extend past the candidate end.
        a = c["start"] - 1.0
        b = max(c["end"] + CAND_POST_S, a + params.window_s)
        b = min(b, a + MAX_LEN_S)
        raw.append(
            Window(
                src,
                a,
                b,
                0.4 + c.get("score", 0) / 100,
                [f"cand {c.get('id')} {c.get('label', '')}".strip()],
            )
        )
    for src, events in layer1.items():
        src_types = (types or {}).get(src, ())
        for ev in events:
            pr = _seed_priority(ev, src_types, style)
            if pr is None:
                continue
            t = ev.get("peak_t", ev["t"])
            if ev.get("kind") == "telemetry" and ev.get("type") in ("coverage", "coverage_masked"):
                a, b = ev["t"], ev["end"]
            else:
                a, b = t - params.pre_s, t + params.post_s
            raw.append(
                Window(
                    src,
                    a,
                    b,
                    pr,
                    [f"{ev['kind']}:{ev.get('label') or ev.get('text') or ev.get('type')}"],
                )
            )
    for pattern, fa, fb in params.forced:
        for src in dur:
            if fnmatch.fnmatch(source_path(src).name.lower(), pattern.lower()):
                raw.append(Window(src, fa, fb, 99.0, [f"forced {pattern}@{fa:g}-{fb:g}"]))
    for w in raw:
        d = dur.get(w.source, w.end)
        w.start, w.end = max(0.0, w.start), min(d, w.end)
    raw = [w for w in raw if w.end - w.start >= 3.0]
    fill = [w for w in raw if any(r.endswith(GAP_FILL_TYPES) for r in w.reasons)]
    # --window-at windows stay exactly as asked: never merged, so the model sees only that
    # stretch; seed windows overlapping one stay as they are (#1739)
    exact = [w for w in raw if any(r.startswith("forced") for r in w.reasons)]
    raw = [w for w in raw if w not in fill and w not in exact]
    raw.sort(key=lambda w: (w.source, w.start))
    merged: list[Window] = []
    for w in raw:
        prev = merged[-1] if merged else None
        if (
            prev
            and prev.source == w.source
            and w.start <= prev.end
            and max(prev.end, w.end) - prev.start <= MAX_LEN_S
        ):
            prev.end = max(prev.end, w.end)
            prev.priority = max(prev.priority, w.priority) + 0.15 * min(prev.priority, w.priority)
            prev.reasons += w.reasons
        else:
            merged.append(Window(w.source, w.start, w.end, w.priority, list(w.reasons)))
    merged += exact
    merged.sort(key=lambda w: -w.priority)
    chosen = merged[: DEFAULT_MAX_WINDOWS if params.max_windows is None else params.max_windows]
    extra = 0
    for w in fill:  # gap fill: never merged, so existing windows keep their cache keys
        if extra >= (params.max_fill_windows or 0):
            break
        if not any(c.source == w.source and w.start < c.end and c.start < w.end for c in chosen):
            chosen.append(w)
            extra += 1
    order = {str(s.path): i for i, s in enumerate(sources)}
    chosen.sort(key=lambda w: (order.get(w.source, 0), w.start))
    for w in chosen:  # whole seconds, outwards: the cache key (Window.key) holds still
        w.start = float(math.floor(round(w.start, 3)))
        w.end = min(dur.get(w.source, math.inf), float(math.ceil(round(w.end, 3))))
        w.end = round(w.end, 1)
    logger.log(
        logging.DEBUG if quiet else logging.INFO,
        "VLM windows: %d raw seeds -> %d merged -> %d kept (+%d gap-fill)",
        len(raw),
        len(merged),
        len(chosen) - extra,
        extra,
    )
    return chosen


# --------------------------------------------------------------------------- media


def frames_for(dur: float, base: int) -> int:
    """Frames for a window: ``base`` up to 18 s, then ~1 per 2.25 s, at most 16."""
    if dur <= 18.0:
        return base
    return max(base, min(16, round(dur / 2.25)))


def grab_frames(
    path: Path, start: float, dur: float, n: int, height: int, hwaccel: bool = True
) -> list[bytes]:
    """Decode ``n`` evenly spaced JPEG frames from ``[start, start + dur]``.

    Frame ``k`` is at ``start + k * dur / n``. Only this window is read.
    """
    try:
        return grab_images(
            path,
            start,
            count=n,
            duration=dur,
            fps=f"{n}/{dur:.3f}",
            height=height,
            quality=4,
            hwaccel="auto" if hwaccel else None,
        )
    except FFmpegError as err:
        logger.debug("frame grab failed: %s", err)
        return []


def _hints(events: list[dict[str, Any]], start: float, end: float) -> str:
    lines = []
    for ev in events:
        t = ev.get("peak_t", ev["t"])
        if not start - 1 <= t <= end:
            continue
        if ev["kind"] == "audio" and ev["label"] in SEED_WEIGHTS:
            lines.append(f"{t - start:.1f}s audio detector: {ev['label']} ({ev['confidence']:.2f})")
        elif ev["kind"] == "telemetry" and ev.get("type") in ("airtime", "crash"):
            lines.append(f"{t - start:.1f}s camera telemetry: {ev['label']}")
        elif ev["kind"] == "ocr" and ev["type"] in (
            "kill",
            "banner",
            "bigtext",
            "crit",
            "fire",
            "multikill",
            "score",
        ):
            extra = " (TEAMKILL)" if ev.get("teamkill") else ""
            # feed kills and other feed verbs: say whose kill it is
            if ev.get("verb") or ev["type"] == "kill":
                extra += (
                    " (the PLAYER killed themselves)"
                    if ev.get("player_kill") and ev.get("player_death")
                    else " (the PLAYER's kill)"
                    if ev.get("player_kill")
                    else " (the PLAYER died)"
                    if ev.get("player_death")
                    else ""
                )
            lines.append(f"{t - start:.1f}s on-screen {ev['type']}: {ev['text']}{extra}")
    return "\n".join(lines[:15])


def build_messages(
    src: Source,
    win: Window,
    frames: list[bytes],
    params: VlmParams,
    game: GamePrompt | None,
    transcript_lines: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    name: str | None = None,
) -> list[dict[str, Any]]:
    """Chat-style messages for one window: text parts and ``image`` parts with the JPEG
    bytes (``jpeg``), turned into a request by :func:`vision_request`.

    ``game`` is the window's :class:`GamePrompt`; None uses the generic (neutral)
    "video game" prompt. A ``game`` that is not gameplay (``play`` false, not combat) gets the
    footage-neutral texts: a "recording", no game name or view, "the people". ``name``: what the prompt calls the source (:func:`source_name`;
    None: its file name).
    """
    if params.action_cam is not None:
        return build_messages_action_cam(
            src, win, frames, params, transcript_lines, events, name=name
        )
    if game is None:
        game = game_prompt(None, None)
    dur = win.end - win.start
    view = f"{game.view} " if game.view else ""
    if game.play:
        intro = (
            f"This is a {dur:.0f}-second window of a {view}{game.name} recording, "
            f"starting at {clock(win.start)} in {name or src.name}. No audio is sent: the "
            "transcript and the detector hints come from its one audio track, which mixes "
            "game sound, the player's microphone and friends on voice chat. "
            f"{len(frames)} frames follow, each labelled with seconds from the window start."
        )
    else:
        intro = (
            f"This is a {dur:.0f}-second window of a recording, "
            f"starting at {clock(win.start)} in {name or src.name}. No audio is sent: the "
            "transcript and the detector hints come from its audio track. "
            f"{len(frames)} frames follow, each labelled with seconds from the window start."
        )
    content: list[dict[str, Any]] = [{"type": "text", "text": intro}]
    content += _media_content(src, win, frames, params, transcript_lines, events)
    content.append(
        {
            "type": "text",
            "text": (
                (
                    DESCRIBE_COMBAT
                    if game.combat
                    else DESCRIBE_NEUTRAL
                    if game.play
                    else DESCRIBE_FOOTAGE
                )
                + (
                    "Use on-screen HUD text only as context; do not transcribe it.\n"
                    if game.play
                    else "Use on-screen text (scores, captions, overlays) only as context; "
                    "do not transcribe it.\n"
                )
                + "Scoring rubric (integers 0-10):\n"
                + game.hype
                + (NON_PLAY_COMBAT if game.combat else "")
                + (FUNNY_COMBAT if game.combat else FUNNY_NEUTRAL)
                + "  highlight_score: how much this window deserves a place in a highlight "
                "montage (max of the best moment's hype and funny, plus 1 if both).\n"
                + (LIVE_PLAY_COMBAT if game.combat else LIVE_PLAY_NEUTRAL if game.play else "")
                + "Event 't' is seconds from the window start. Reply with JSON only: "
                '{"events": [{"t": number, "what": str, "funny": int, '
                '"hype": int}], "summary": str, '
                + ('"live_play": bool, ' if game.play else "")
                + '"funny_score": int, '
                '"highlight_score": int, "label": "2-4 word slug"}'
            ),
        }
    )
    return [{"role": "user", "content": content}]


def _media_content(
    src: Source,
    win: Window,
    frames: list[bytes],
    params: VlmParams,
    transcript_lines: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Frames, transcript and hints of a window, and the user's ``params.context`` words
    (shared by the prompts)."""
    dur = win.end - win.start
    content: list[dict[str, Any]] = []
    step = dur / max(1, len(frames))
    for i, jpg in enumerate(frames):
        content.append({"type": "text", "text": f"Frame {i + 1} @ {i * step:.1f}s:"})
        content.append({"type": "image", "jpeg": jpg})
    if params.transcript:
        ex = transcript_excerpt(transcript_lines, src.path, win.start, win.end)
        content.append(
            {
                "type": "text",
                "text": "Speech transcript (automatic, may contain "
                "errors; seconds from window start):\n" + (ex or "(none)"),
            }
        )
    if h := _hints(events, win.start, win.end):
        content.append({"type": "text", "text": "Detector hints (automatic, may be wrong):\n" + h})
    if block := context_block(params.context):
        content.append({"type": "text", "text": block})
    return content


def build_messages_action_cam(
    src: Source,
    win: Window,
    frames: list[bytes],
    params: VlmParams,
    transcript_lines: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    name: str | None = None,
) -> list[dict[str, Any]]:
    """Action-cam variant of :func:`build_messages` (adds the ``tags`` rubric), worded for
    the project's activity (``params.action_cam``); ``name`` as there."""
    w = params.action_cam or default_wording()
    dur = win.end - win.start
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"This is a {dur:.0f}-second window of a {w.text('recording')}, starting at "
                f"{clock(win.start)} in {name or src.name}. No audio is sent: the transcript and "
                f"the detector hints come from the camera microphone ({w.text('audio')}). "
                f"{len(frames)} frames follow, each labelled with "
                "seconds from the window start."
            ),
        }
    ]
    content += _media_content(src, win, frames, params, transcript_lines, events)
    content.append(
        {
            "type": "text",
            "text": (
                "Describe what actually happens in this window, in time order: "
                f"{w.text('describe')}. Camera telemetry hints (accelerometer) are reliable "
                "for airtime and impacts. Use the transcript and detector hints for laughter, "
                "cheering and screams.\n"
                + w.tag_help()
                + "Scoring rubric (integers 0-10):\n"
                + f"  hype: {w.text('hype')}\n"
                + "  funny: 0-1 nothing funny; 3-4 light banter; 6-7 a clear joke or people "
                "laughing; 8-10 everyone laughing hard, a ridiculous fall.\n"
                f"  highlight_score: how much this window deserves a place in a {w.text('edit')} "
                f"({w.text('idle')} score low unless friends do something funny).\n"
                "Event 't' is seconds from the window start. Reply with JSON only: "
                '{"events": [{"t": number, "what": str, "funny": int, '
                '"hype": int}], "summary": str, "tags": {<tag>: int, ...}, '
                '"funny_score": int, "highlight_score": int, "label": "2-4 word slug"}'
            ),
        }
    )
    return [{"role": "user", "content": content}]


def parse_reply(reply: str | dict[str, Any]) -> dict[str, Any] | None:
    """Sanitise the model's reply, its JSON object or the text of one (None if unusable)."""
    data = reply if isinstance(reply, dict) else json_object(reply or "", scan=False)
    if data is None:
        return None

    def score(v: Any) -> int:
        try:
            return max(0, min(10, round(float(v))))
        except (TypeError, ValueError):
            return 0

    events = []
    for ev in data.get("events") or []:
        if len(events) >= MAX_EVENTS:
            break
        if isinstance(ev, dict) and ev.get("what"):
            try:
                t = float(ev.get("t", 0))
            except (TypeError, ValueError):
                t = 0.0
            events.append(
                {
                    "t": t,
                    "what": str(ev["what"])[:200],
                    "funny": score(ev.get("funny")),
                    "hype": score(ev.get("hype")),
                }
            )
    out = {
        "summary": str(data.get("summary", ""))[:600],
        "events": events,
        "highlight_score": score(data.get("highlight_score")),
        "funny_score": score(data.get("funny_score")),
        "label": slugify(str(data.get("label", "")), 40, ""),
    }
    if isinstance(data.get("tags"), dict):
        out["tags"] = {t: score(data["tags"].get(t)) for t in ACTION_CAM_TAGS}
    if isinstance(data.get("live_play"), bool):  # anything else: not said, so no clamp
        out["live_play"] = data["live_play"]
    return out


NON_PLAY_HYPE = 1  # the highest event hype of a window whose reply says it is not live play


def clamp_non_play(parsed: dict[str, Any]) -> dict[str, Any]:
    """``parsed`` (:func:`parse_reply`) with its events' hype at most :data:`NON_PLAY_HYPE`
    when the reply says the window is not live play (``live_play`` false; missing: as it is),
    and ``clamped``, the number of events lowered. The window's ``highlight_score`` is capped
    at the larger of :data:`NON_PLAY_HYPE` and its ``funny_score`` (the score before, when
    lowered, in ``highlight_before``), so a funny window keeps its place; funny stays (#1739)."""
    if parsed.get("live_play") is not False:
        return parsed
    events = [{**ev, "hype": min(ev["hype"], NON_PLAY_HYPE)} for ev in parsed["events"]]
    lowered = sum(ev["hype"] > NON_PLAY_HYPE for ev in parsed["events"])
    out = {**parsed, "events": events, "clamped": lowered}
    cap = max(NON_PLAY_HYPE, parsed["funny_score"])
    if parsed["highlight_score"] > cap:
        out["highlight_score"], out["highlight_before"] = cap, parsed["highlight_score"]
    return out


def log_non_play(results: list[dict[str, Any]]) -> None:
    """One INFO line per source with windows whose reply said they are not live play: how
    many, and how many of their events :func:`clamp_non_play` lowered."""
    by_source: dict[str, list[int]] = {}
    for r in results:
        if r.get("live_play") is False:
            counts = by_source.setdefault(r["source"], [0, 0])
            counts[0] += 1
            counts[1] += r.get("clamped", 0)
    for src, (windows, lowered) in by_source.items():
        logger.info(
            "VLM %s: %d window(s) not live play, %d event(s) clamped to hype %d",
            source_path(src).name,
            windows,
            lowered,
            NON_PLAY_HYPE,
        )


# --------------------------------------------------------------------------- driver


def vision_request(messages: list[dict[str, Any]]) -> tuple[str, list[bytes]]:
    """The prompt text and JPEG frames of :func:`build_messages`' messages, for
    :meth:`cutpoint.vision.VisionRater.describe`.

    The text parts are joined by newlines; each frame becomes an ``[image N]`` marker after
    its "Frame N @ ...s:" label, the frames following in that order.
    """
    lines: list[str] = []
    images: list[bytes] = []
    for msg in messages:
        if msg["role"] != "user":
            continue
        for part in msg["content"]:
            if part["type"] == "text":
                lines.append(part["text"])
            elif part["type"] == "image":
                images.append(part["jpeg"])
                marker = f"[image {len(images)}]"
                lines[-1:] = [f"{lines[-1]} {marker}"] if lines else [marker]
    return "\n".join(lines), images


def _ask(
    rater: VisionRater,
    msgs: list[dict[str, Any]],
    params: VlmParams,
    attempt: int,
    play: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One request for a window: (reply object, usage); ``play``: the gameplay prompts' reply,
    with ``live_play``. Raises :class:`VlmRequestError` when it fails."""
    if params.action_cam is not None:
        schema = RESPONSE_SCHEMA_ACTION_CAM
    else:
        schema = RESPONSE_SCHEMA_PLAY if play else RESPONSE_SCHEMA
    prompt, images = vision_request(msgs)
    data = rater.describe(
        prompt,
        images,
        schema,
        num_ctx=NUM_CTX,
        # Ollama's structured output indents the JSON: 700 tokens cut off a full reply
        num_predict=2 * MAX_TOKENS,
        temperature=0.2 if attempt == 0 else 0.0,
        seed=RATING_SEED,
    )
    if data is None:
        raise VlmRequestError("no usable reply from the vision model")
    return data, {"prompt_tokens": rater.last_prompt_tokens}


def source_name(server: VisionRater, src: Source, number: int) -> str:
    """What a prompt calls ``src``, the ``number``-th source of the run (from 1): its file name
    for a vision model on this machine (:attr:`~cutpoint.vision.VisionRater.local`), else
    ``source <number>``: a file name is host information, never sent to a hosted provider or
    an Ollama on another machine (A653)."""
    return src.name if getattr(server, "local", False) is True else f"source {number}"


def _result(rec: dict[str, Any], win: Window, play: bool) -> dict[str, Any]:
    """A described window as :func:`describe_windows` returns it: the cached reply (its
    non-play clamp applied for a gameplay window), the window's reasons and priority."""
    return {
        **(clamp_non_play(rec) if play else rec),
        "reasons": win.reasons,
        "priority": win.priority,
    }


def seeded(params: VlmParams) -> bool:
    """Whether the requests of ``params.model`` carry :data:`~cutpoint.vision.RATING_SEED`
    (``"seed"`` in a cached description): Ollama's do (a model without ``provider@``, from
    before the key named one, too); a hosted Vision role's cannot (#1866)."""
    provider, at, _ = params.model.partition("@")
    return not at or provider == "ollama"


def unseeded(rec: dict[str, Any], params: VlmParams) -> bool:
    """Whether the cached description ``rec`` was asked of an Ollama without the seed, before
    #1871: asked again when the model answers, kept while it does not."""
    return seeded(params) and rec.get("seed") != RATING_SEED


STALE_STAMP = ""  # the transcript_stamp of a description cached before a newer transcript


def excerpt_key(
    src: Source, start: float, end: float, params: VlmParams, lines: list[dict[str, Any]]
) -> str | None:
    """A hash of the transcript excerpt a request for the window ``start``-``end`` sends
    (:func:`_media_content`), kept with its cached description as ``transcript_stamp``: a
    description is reused only while the excerpt is the same, so a transcript made again asks
    only the windows whose lines changed. None when ``params.transcript`` is off (no excerpt is
    sent)."""
    if not params.transcript:
        return None
    return cache.params_hash(transcript_excerpt(lines, src.path, start, end), 16)


def _load_store(
    src: Source, cpath: Path, params: VlmParams, lines: list[dict[str, Any]]
) -> dict[str, Any]:
    """The window cache ``cpath`` of ``src``. With the transcript on, a description without a
    ``transcript_stamp`` (cached before descriptions recorded one) gets the stamp of its
    window's excerpt now when no cached transcript of the source is newer than the file
    (:func:`~cutpoint.crash.unstamped_ok`), else :data:`STALE_STAMP`, which no excerpt
    matches (asked again, kept while no model can be asked); the file keeps that the next time
    it is saved."""
    from cutpoint.crash import file_mtime_ns, unstamped_ok  # noqa: PLC0415

    store = cache.load_json(cpath) or {"windows": {}}
    old = [k for k, r in store["windows"].items() if "transcript_stamp" not in r]
    if not params.transcript or not old:
        return store
    if unstamped_ok(src.path, file_mtime_ns(cpath)):
        for k in old:
            rec = store["windows"][k]
            rec["transcript_stamp"] = excerpt_key(src, rec["start"], rec["end"], params, lines)
    else:
        for k in old:
            store["windows"][k]["transcript_stamp"] = STALE_STAMP
    return store


MAX_FAILS_IN_A_ROW = 3  # windows without a reply in a row after which the layer stops
MAX_TIMEOUTS_IN_A_ROW = 2  # timed-out windows (a stalled server) after which it stops; #1480


def describe_windows(
    server: VisionRater | None,
    sources: dict[str, Source],
    windows: list[Window],
    params: VlmParams,
    prompts: dict[str, GamePrompt],
    transcript_lines: list[dict[str, Any]],
    layer1: dict[str, list[dict[str, Any]]],
    force: bool = False,
    fails: int = 0,
    timeouts: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Describe every window (cached per source + window + parameters).

    Args:
        server: The shared vision client (its :meth:`~cutpoint.vision.VisionRater.available`
            already checked), or None to use cached results only.
        sources: ``{source_path: Source}``.
        windows: Windows from :func:`select_windows`.
        params: VLM parameters.
        prompts: ``{source_path: game prompt}`` (missing: a generic video game).
        transcript_lines: Parsed transcript.txt.
        layer1: Layer-1 events per source (for hints).
        force: Ignore cached results (until the layer has stopped). A description an Ollama gave
            without the seed (:func:`unseeded`) is asked again like that, but it is also the
            result of a window that is not asked: with ``server`` None, after the layer
            stopped, or when the new request fails (not counted as ``cached``).
        fails: Windows in a row without a usable reply before this call (a batch before);
            ``stats["streak"]`` gives the count at its end.
        timeouts: Windows in a row that timed out before this call, not reset by another
            failure, only by a reply (``stats["timeout_streak"]`` at its end). A timed-out
            window is skipped, not asked again; :data:`MAX_TIMEOUTS_IN_A_ROW` stop the layer.

    Returns:
        (window results, stats).
    """
    results: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "requested": len(windows),
        "ok": 0,
        "failed": 0,
        "cached": 0,
        "seconds": [],
        "prompt_tokens": [],
    }
    caches: dict[str, tuple[Path, dict[str, Any]]] = {}
    numbers = {path: n for n, path in enumerate(sources, 1)}  # "source N" in a hosted prompt
    for win in windows:
        src = sources[win.source]
        prompt = prompts.get(win.source)
        # a gameplay reply has live_play (not the action-cam one, nor that of footage that is
        # not gameplay); no prompt is the generic gameplay one. The cache keeps the reply as it
        # came, and its non-play clamp is applied on the way out (#1739, #1795)
        play = params.action_cam is None and (prompt is None or prompt.play)
        if win.source not in caches:
            cpath = layer_cache_path(src.cdir, "vlm", params.key(prompt))
            caches[win.source] = (cpath, _load_store(src, cpath, params, transcript_lines))
        cpath, store = caches[win.source]
        hit = store["windows"].get(win.key)
        excerpt = excerpt_key(src, win.start, win.end, params, transcript_lines)
        # asked with other transcript lines: asked again, kept while no model can be asked
        stale = bool(hit) and excerpt is not None and hit.get("transcript_stamp") != excerpt
        old = bool(hit) and (stale or unseeded(hit, params))  # asked again (#1871)
        stopped = "stopped" in stats
        if hit and (stopped or (not force and (not old or server is None))):
            # one to be asked again is not counted as cached
            if not old or (not stale and server is not None):
                stats["cached"] += 1
            results.append(_result(hit, win, play))
            continue
        if server is None or stopped:  # a stopped layer keeps only the cache
            continue
        t0 = time.perf_counter()
        frames = grab_frames(
            src.io_path,
            win.start,
            win.end - win.start,
            frames_for(win.end - win.start, params.frames),
            FRAME_HEIGHT,
        )
        if not frames:
            logger.warning("%s %s: no frames decoded; skipping", src.name, win.key)
            stats["failed"] += 1
            if hit and old and not force:  # the description from before is still the best one
                results.append(_result(hit, win, play))
            continue
        msgs = build_messages(
            src,
            win,
            frames,
            params,
            prompt,
            transcript_lines,
            layer1.get(win.source, []),
            name=source_name(server, src, numbers[win.source]),
        )
        parsed, usage, err = None, {}, None
        timed_out = False
        for attempt in range(2):
            try:
                reply, usage = _ask(server, msgs, params, attempt, play)
                parsed = parse_reply(reply)
                if parsed:
                    break
            except (VlmRequestError, KeyError, ValueError) as e:  # retry once
                err = str(e)
                logger.warning("%s %s: VLM request failed: %s", src.name, win.key, e)
                if getattr(server, "timed_out", False) is True:
                    timed_out = True  # a stalled server: no retry of this window
                    break
        elapsed = round(time.perf_counter() - t0, 1)
        if not parsed:
            stats["failed"] += 1
            logger.warning("%s %s: unusable VLM reply (%s)", src.name, win.key, err)
            if hit and old and not force:  # the description from before is still the best one
                results.append(_result(hit, win, play))
            fails += 1
            if timed_out:
                timeouts += 1
            if timeouts >= MAX_TIMEOUTS_IN_A_ROW:
                stats["stopped"] = (
                    f"{timeouts} windows timed out with no answered window between them"
                )
            elif fails >= MAX_FAILS_IN_A_ROW:
                stats["stopped"] = f"{fails} requests in a row failed"
            continue
        fails = timeouts = 0
        if not play:  # asked for in a gameplay reply only
            parsed.pop("live_play", None)
        rec = {
            "source": win.source,
            "start": win.start,
            "end": win.end,
            **parsed,
            "frames": len(frames),
            "elapsed_s": elapsed,
            "prompt_tokens": usage.get("prompt_tokens"),
            **({"seed": RATING_SEED} if seeded(params) else {}),
            **({"transcript_stamp": excerpt} if excerpt is not None else {}),
        }
        store["windows"][win.key] = rec
        cache.save_json(cpath, {**store, "params": params.key(prompt)})
        stats["ok"] += 1
        stats["seconds"].append(elapsed)
        stats["prompt_tokens"].append(usage.get("prompt_tokens"))
        shown = clamp_non_play(rec) if play else rec
        results.append(_result(rec, win, play))
        tokens = usage.get("prompt_tokens")
        logger.info(
            "VLM %s %s-%s (%.1fs%s): hl %d funny %d '%s' %s",
            src.name,
            clock(win.start),
            clock(win.end),
            elapsed,
            "" if tokens is None else f", {tokens} tok",
            shown["highlight_score"],
            parsed["funny_score"],
            parsed["label"],
            parsed["summary"][:100],
        )
    stats["streak"] = fails
    stats["timeout_streak"] = timeouts
    return results, stats


def windows_to_events(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten VLM window results into events (absolute time)."""
    out = []
    for r in results:
        dur = r["end"] - r["start"]
        for ev in r["events"]:
            t = r["start"] + min(max(0.0, ev["t"]), dur)
            out.append(
                {
                    "source": r["source"],
                    "t": round(t, 2),
                    "end": round(t, 2),
                    "kind": "vlm",
                    "type": "vlm",
                    "label": ev["what"],
                    "funny": ev["funny"],
                    "hype": ev["hype"],
                    "confidence": round(max(ev["funny"], ev["hype"]) / 10, 2),
                }
            )
    return out
