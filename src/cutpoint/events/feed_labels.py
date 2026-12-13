"""Labels for the regions HUD discovery proposes, from the shared vision model.

Discovery's rules tell a kill feed from other text by where it is and how it changes, which
fails when a loadout box changes more than the feed, or when stream chat sits next to it. After
discovery, each proposal is shown to the vision model (the one ``cutpoint events`` and
``analyze --vision`` use: Ollama, or a hosted Vision model the user allowed) as up to
:data:`CROPS` crops of the proposal from frames where it had text, with its position in words,
and the model says what the area is used for (:data:`LABELS`). The model never draws a box: it
only names rectangles discovery found. The crops are of frames whose text there differs
(:func:`pick_frames`); an answer that decides how the area is read (:data:`SECOND_LOOK`) is
kept only when the model gives it again for other frames.

The labels are stored in the discovered preset (``discovery.labels``), so it runs once per game.
A label answer is cached per proposal in ``<discovery folder>/feed_labels.json``, keyed on the
model (provider, host and model id), the rectangle and the frames shown.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache, progress
from cutpoint.errors import LowMemoryError
from cutpoint.events.discover import (
    REF_H,
    REF_W,
    _common_picture,
    _lines,
    _norm_text,
    _picture,
    boxes_in,
)
from cutpoint.events.picture import FULL, Picture
from cutpoint.events.regions import ref_map
from cutpoint.imageio import read_image

logger = logging.getLogger(__name__)

# bump when the prompt, schema or crops change: cached labels are not reused, and every
# installed discovered preset of an older version is discovered again once (``discovery.label_v``,
# :mod:`cutpoint.events.discover_run`); 3: ``player_popup``, crops by line diversity, a second
# look (#1534)
LABEL_VERSION = 3
LABELS = ("kill_feed", "player_popup", "chat", "notice", "banner", "menu", "readout", "other")
# answers between which the crops shown can flip the label (a popup next to a feed's rows, a
# popup's "+" numbers): asked once more with other frames, kept only when both agree (#1534)
SECOND_LOOK = ("kill_feed", "player_popup", "readout", "notice")
CROPS = 4  # crops per call
MARGIN = 0.15  # crop margin, share of the proposal's size
MARGIN_MIN = 16  # ...and at least this many reference pixels
CROP_MIN_SIDE = 256  # crops are upscaled until the short side is this long...
CROP_MAX_SIDE = 1280  # ...but the long side stays within this
MAX_CALLS = 12  # proposals asked about per game
SKIP_KINDS = ("readout", "banner", "score")  # the rules are confident about these
STOP_AFTER = 2  # failed calls in a row after which the rest are not asked
ASK_TIMEOUT = 60  # seconds a call may take
# ...but loading the model into an Ollama (#796) is a request of its own before the first call
# (VisionRater.load), and gets as long as one of the VLM layer's requests
# (VisionRater._rate_frames) or a local AI Chat read (CHAT_TIMEOUT_S). An Ollama that refuses
# that request gives the first call this timeout instead, as it then loads the model
FIRST_ASK_TIMEOUT = 300
LABEL_NUM_CTX = 16384  # the load and every call ask for the same context (no reload)
# all the calls of one discovery together (the model load not counted): a slow model labels the
# best guesses for a kill feed (candidates() asks them first) and the rules decide the rest.
LABEL_BUDGET = 120
MIN_ASK = 15  # seconds of budget a call needs at least; with less left nothing more is asked
# A call that runs out of its timeout is skipped (its frame or crop gets no answer); this many
# in a row, with no answered call between them, end the calls of the game: a stalled server
# (#845, #1086). Counted across the HUD map and the feed labels of one game, as the VLM layer's
# vlm_windows.MAX_TIMEOUTS_IN_A_ROW (#1480)
MAX_TIMEOUTS_IN_A_ROW = 2


class StopLabelling(Exception):
    """Raised by a :data:`Labeler`'s ``ask`` when no more calls should go out (the model is
    too slow, or the budget is spent); the labels so far are kept."""


class SkipCall(StopLabelling):
    """Raised by :meth:`VisionCalls.ask` when a call timed out but the next may still be asked:
    its frame or crop is skipped. A caller that does not catch it stops as for
    :class:`StopLabelling`."""


SCHEMA = {
    "type": "object",
    "properties": {
        "text_in_box": {"type": "string"},
        "label": {"type": "string", "enum": list(LABELS)},
    },
    "required": ["text_in_box", "label"],
}
_DEFS = (
    "Labels:\n"
    "- kill_feed: the game's own list of recent kills/eliminations between any players; each "
    "row names a killer and a victim (weapon icon or verb between).\n"
    "- player_popup: short lines that appear for a moment, often near the centre or "
    "bottom-centre, telling the player what they themselves just did or earned (their own "
    "hits, kills, assists, captures), often with '+' numbers; it names no killer and victim "
    "side by side.\n"
    "- chat: messages typed by people (stream viewers or players): a name followed by a "
    "message.\n"
    "- notice: short game callouts or hints that are not points for the player's own actions "
    "(objective, location name, status line, 'friendly fire active').\n"
    "- banner: large centred text announcing a phase or result (round won, action phase, "
    "1 vs 4).\n"
    "- menu: menu, waiting, settings, loadout or spawn select screen text.\n"
    "- readout: numbers that stay in one place and change value (health, ammo, speed, match "
    "score, timer, FPS).\n"
    "- other: anything else, or nothing there.\n"
)
_PROMPT = (
    "These are {n} crops of the same screen area ({where}) taken from different moments of a "
    "recorded game stream. Decide what that screen area is used for.\n"
    + _DEFS
    + "Describe briefly what text is in the crops, then give the label."
)

Labeler = Callable[[list[dict[str, Any]], list[dict[str, Any]], Path], dict[str, dict[str, str]]]


def where(p: dict[str, Any], pic: Picture = FULL) -> str:
    """The proposal's position in words: ``top-right of the screen, 337x53 px of 1920x1080``.
    Top, middle or bottom and left, centre or right are thirds of the picture ``pic`` the
    proposal was found on (:func:`picture_of`; the whole reference on a 16:9 frame), so a
    region on a letterboxed picture gets its place on that picture (#1559)."""
    cx, cy = p["x"] + p["w"] / 2 - pic.x, p["y"] + p["h"] / 2 - pic.y
    v = "top" if cy < pic.h / 3 else "bottom" if cy > 2 * pic.h / 3 else "middle"
    h = "left" if cx < pic.w / 3 else "right" if cx > 2 * pic.w / 3 else "centre"
    return f"{v}-{h} of the screen, {p['w']}x{p['h']} px of {REF_W}x{REF_H}"


def picture_of(p: dict[str, Any], frames: list[dict[str, Any]]) -> Picture:
    """The picture the proposal ``p`` was measured against (its ``evidence``), else the most
    common one of ``frames`` (those shown of it); FULL on 16:9 footage."""
    key = (p.get("evidence") or {}).get("picture")
    return Picture.from_key(key) if key else _common_picture(_picture(f) for f in frames)


def pick_frames(
    frames: list[dict[str, Any]],
    p: dict[str, Any],
    n: int = CROPS,
    skip: frozenset[str] | set[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Up to ``n`` frames, spread over the footage, where the proposal ``p`` had text that
    differs: of the frames that show the same lines there (OCR text, letters and digits only)
    only the first counts, so busy frames do not crowd out the others (#1534). ``skip``: ids of
    frames not to pick (those shown before)."""
    picked: list[dict[str, Any]] = []
    shown: set[frozenset[str]] = set()
    for f in sorted(frames, key=lambda f: (f["source"], f["t"])):
        bs = boxes_in(f, p["x"], p["y"], p["w"], p["h"])
        lines = frozenset(_norm_text(" ".join(b["text"] for b in ln)) for ln in _lines(bs))
        lines -= {""}
        if not lines or lines in shown:
            continue
        shown.add(lines)
        if str(f["id"]) not in skip:
            picked.append(f)
    if len(picked) <= n:
        return picked
    return [picked[round(i * (len(picked) - 1) / (n - 1))] for i in range(n)]


def crop_jpeg(img: np.ndarray, p: dict[str, Any]) -> bytes | None:
    """The JPEG of proposal ``p`` plus a margin, cut from a frame of any size (placed in the
    reference by :func:`~cutpoint.events.regions.ref_map`) and upscaled so the short side is
    :data:`CROP_MIN_SIDE` px."""
    import cv2  # noqa: PLC0415

    m = ref_map(img.shape[1], img.shape[0])
    mx, my = max(MARGIN_MIN, p["w"] * MARGIN), max(MARGIN_MIN, p["h"] * MARGIN)
    x0, y0 = max(0, int(m.px_x(p["x"] - mx))), max(0, int(m.px_y(p["y"] - my)))
    x1 = min(img.shape[1], int(m.px_x(p["x"] + p["w"] + mx)))
    y1 = min(img.shape[0], int(m.px_y(p["y"] + p["h"] + my)))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    scale = max(1.0, CROP_MIN_SIDE / min(crop.shape[:2]))
    if max(crop.shape[:2]) * scale > CROP_MAX_SIDE:
        scale = min(scale, CROP_MAX_SIDE / max(crop.shape[:2]))
    if scale != 1.0:
        crop = cv2.resize(
            crop,
            (max(32, int(crop.shape[1] * scale)), max(32, int(crop.shape[0] * scale))),
            interpolation=cv2.INTER_LANCZOS4,
        )
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes() if ok else None


def candidates(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The proposals to ask about, best guesses for a kill feed first (feeds, notices outside
    the other regions, other notices and score popups, the rest), at most :data:`MAX_CALLS`.
    Readouts, banners and score readouts are not asked about."""

    def rank(p: dict[str, Any]) -> int:
        if p["kind"] == "feed":
            return 0
        if p.get("evidence", {}).get("outside"):
            return 1
        return 2 if p["kind"] in ("notice", "popup") else 3

    todo = [p for p in proposals if p["kind"] not in SKIP_KINDS]
    return sorted(todo, key=rank)[:MAX_CALLS]


def _key(model: str, p: dict[str, Any], frames: list[dict[str, Any]], pic: Picture = FULL) -> str:
    """The cache key of an answer; a picture that is not the whole reference is part of it, as
    the position words are measured against it (16:9 keys stay as they were)."""
    return cache.params_hash(
        {
            "v": LABEL_VERSION,
            "model": model,
            "prompt": cache.params_hash({"p": _PROMPT, "s": SCHEMA}, 8),
            "box": [p["x"], p["y"], p["w"], p["h"]],
            "frames": [f["id"] for f in frames],
        }
        | ({} if pic == FULL else {"picture": pic.key()}),
        16,
    )


def label_proposals(
    proposals: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    frame_dir: Path,
    ask: Callable[[str, list[bytes], dict[str, Any]], dict[str, Any] | None],
    model: str,
) -> dict[str, dict[str, str]]:
    """Ask the vision model what each candidate proposal is. An answer in
    :data:`SECOND_LOOK` is asked once more with up to :data:`CROPS` other frames
    (:func:`pick_frames`); it is kept only when both answers agree (no label otherwise: the
    rules decide), or when there are no other frames to show.

    Args:
        proposals: Discovery's proposals (:func:`cutpoint.events.discover.cluster_regions`).
        frames: The gameplay frames discovery OCR'd.
        frame_dir: Folder of their JPEGs (``frames/``); the cache file is next to it.
        ask: ``(prompt, jpegs, schema) -> reply dict or None``.
        model: The model's cache key (provider, host and model id). ``ask`` may raise
            :class:`StopLabelling` to end the labelling; the labels so far are kept, or
            :class:`SkipCall` to skip the proposal it asked about.

    Returns:
        ``{proposal name: {"label": ..., "model": ...}}`` for the proposals the model
        labelled.
    """

    path = frame_dir.parent / "feed_labels.json"
    stored = cache.load_json(path)
    store: dict[str, Any] = stored if isinstance(stored, dict) else {}
    images: dict[str, np.ndarray | None] = {}
    out: dict[str, dict[str, str]] = {}
    failed = [0]

    def answer(p: dict[str, Any], picked: list[dict[str, Any]]) -> str | None:
        """The label for ``p`` shown on the frames ``picked``: cached, or asked (None: no
        crop, or no usable answer). Raises :class:`StopLabelling`."""
        pic = picture_of(p, picked)
        key = _key(model, p, picked, pic)
        hit = store.get(key)
        if isinstance(hit, dict) and hit.get("label") in LABELS:
            return str(hit["label"])
        jpegs = []
        for f in picked:
            if f["frame"] not in images:
                images[f["frame"]] = read_image(frame_dir / f["frame"])
            img = images[f["frame"]]
            jpeg = crop_jpeg(img, p) if img is not None else None
            if jpeg:
                jpegs.append(jpeg)
        if not jpegs:
            return None
        reply = ask(_PROMPT.format(n=len(jpegs), where=where(p, pic)), jpegs, SCHEMA)
        label = reply.get("label") if reply else None
        if label not in LABELS:
            failed[0] += 1
            if failed[0] >= STOP_AFTER:
                raise StopLabelling("the vision model gave no usable answer")
            return None
        failed[0] = 0
        store[key] = {"label": label}
        cache.save_json(path, store)
        return str(label)

    for p in candidates(proposals):
        picked = pick_frames(frames, p)
        if not picked:
            continue
        try:
            label = answer(p, picked)
            if label in SECOND_LOOK:
                other = pick_frames(frames, p, skip={str(f["id"]) for f in picked})
                again = answer(p, other) if other else label
                if again != label:
                    # what the model read (names, chat) is not kept: only its labels
                    logger.debug("Feed label %s: %s, then %s; no label", p["name"], label, again)
                    continue
        except SkipCall as why:
            logger.info("Feed labels: %s; %s is left to the rules", why, p["name"])
            continue
        except StopLabelling as why:
            logger.info("Feed labels: %s; the rules decide the rest", why)
            break
        if label is None:
            continue
        logger.debug("Feed label %s: %s", p["name"], label)
        out[p["name"]] = {"label": label, "model": model}
    return out


def incomplete(data: Any) -> list[str]:
    """The steps a vision timeout left without answers in a preset's or a proposal's discovery
    (``discovery.vision_incomplete``, #1086); none for an older file."""
    disc = data.get("discovery") if isinstance(data, dict) else None
    steps = disc.get("vision_incomplete") if isinstance(disc, dict) else None
    return [str(s) for s in steps] if isinstance(steps, list) else []


def wants_relabel(preset: Any, presets_dir: Path, project_dir: Path | None = None) -> bool:
    """Whether an existing preset is discovered again once for its labels (#1534): a discovered
    preset installed in the user's presets folder ``presets_dir`` whose ``discovery.label_v`` is
    not :data:`LABEL_VERSION` (none: labelled by an older version, or discovered without the
    vision model) or whose kill feed was made before it took in the proposals it holds
    (:func:`cutpoint.events.hud_map.stale_feed_parts`, #1706), or whose discovery a vision
    timeout left incomplete (:func:`incomplete`, #1086). A project preset (in ``project_dir``)
    is discovered again only for the latter."""
    path = getattr(preset, "path", None)
    if path is None or getattr(preset, "source", "") != "discovered":
        return False
    try:
        folder = Path(path).resolve().parent
        user = folder == Path(presets_dir).resolve()
        project = project_dir is not None and folder == Path(project_dir).resolve()
    except OSError:
        return False
    if not (user or project):
        return False
    data = cache.load_json(path)
    disc = data.get("discovery") if isinstance(data, dict) else None
    if not isinstance(disc, dict):
        return False
    from cutpoint.events.hud_map import stale_feed_parts  # noqa: PLC0415 (it imports this module)

    return bool(incomplete(data)) or (
        user and (disc.get("label_v") != LABEL_VERSION or stale_feed_parts(data))
    )


def model_key(rater: Any) -> str:
    """The model's cache key, as the VLM layer's: ``provider@host:model`` (an Ollama's host is
    that of its URL)."""
    from cutpoint.assistant.providers import host_port  # noqa: PLC0415 (imports vision)

    hosted = rater.provider_name != "ollama"
    host = rater.host if hosted else host_port(rater.url)
    return f"{rater.provider_name}@{host}:{rater.model}"


class VisionCalls:
    """The shared vision client's calls during one run's discoveries: the vision HUD map
    (:mod:`cutpoint.events.hud_map`) and the feed labels ask through one of these, so they share
    the model check, the model load and the budget of a game.

    It asks nothing when the model is not there: an Ollama that does not answer or lacks the
    model (an INFO line), a provider the user has not allowed for Vision (the
    ``vision_consent_needed`` warning, :meth:`~cutpoint.vision.VisionRater.warn_consent`). An
    Ollama model is loaded by a request of its own first; when ``/api/ps`` shows it on the CPU
    alone nothing is asked: it takes minutes per call (#845: 4 crops, about 3 min on a
    4-core CPU), so the rules decide. The calls of one game share a budget
    (:meth:`begin`); one that times out is skipped (:class:`SkipCall`) and
    :data:`MAX_TIMEOUTS_IN_A_ROW` in a row end the calls of that game (:class:`StopLabelling`);
    a model that loads on the CPU alone or does not load in time ends those of the run. The steps
    (:attr:`step`) of a game a timeout left without answers are :meth:`timed_out_steps`.
    """

    def __init__(self, rater: Any) -> None:
        self.rater = rater
        self.ok: bool | None = None  # rater usable, asked once
        self.ollama = rater.provider_name == "ollama"
        self.stop: list[str] = []  # why the model cannot answer: the same for every game
        self.deadline: list[float] = []  # set after a game's first call: the budget from then
        self.budget: float = LABEL_BUDGET
        self.carry: object = None  # the game whose next begin() keeps the budget (carry_over)
        self.cold = False  # the load request was refused: the next call loads the model
        self.step = "vision calls"  # what the calls are for, in the timeout record
        self.game = ""  # the game of the calls (begin)
        self.in_a_row = 0  # timed-out calls of this game with no answered one since
        self.timed_out: dict[str, list[str]] = {}  # game -> steps with a timed-out call
        self.load_timed_out = False  # the model did not load in time: no call of the run

    def usable(self) -> bool:
        """Whether the model answers (asked once per run)."""
        if self.ok is None:
            if self.rater.consent_needed:
                self.rater.warn_consent()
                self.ok = False
            else:
                self.ok = bool(self.rater.available())
                if not self.ok:
                    logger.info("No vision model answers; the rules decide")
        return self.ok

    def begin(self, game: object, budget: float) -> None:
        """Start the calls of ``game`` (its frame folder) with ``budget`` seconds, unless the
        calls before handed their budget on to it (:meth:`carry_over`): the HUD map and the
        feed labels of one discovery share one budget."""
        if self.carry is not None and self.carry == game:
            self.carry = None
            return
        self.carry = None
        self.budget = budget
        self.deadline.clear()
        self.game = str(game)
        self.in_a_row = 0
        self.timed_out[self.game] = []

    def timed_out_steps(self, game: object) -> list[str]:
        """The steps (:attr:`step`) of ``game``'s calls since its :meth:`begin` that a timeout
        left without answers: a call that ran out of its time, or a model that did not load in
        time."""
        return list(self.timed_out.get(str(game), []))

    def _note_timeout(self) -> None:
        steps = self.timed_out.setdefault(self.game, [])
        if self.step not in steps:
            steps.append(self.step)

    def carry_over(self, game: object) -> None:
        """Let the next :meth:`begin` for ``game`` go on with what is left of this budget."""
        self.carry = game

    def _warm(self) -> None:
        """Load an Ollama model before its first call, with its own long timeout (#796), so
        the calls then get ASK_TIMEOUT. Raises :class:`StopLabelling` when no call should go
        out (it runs on the CPU alone, or did not load in time)."""
        rater = self.rater
        if self.stop:
            raise StopLabelling(self.stop[0])
        if self.ollama and not rater.used:
            if rater.load(FIRST_ASK_TIMEOUT, num_ctx=LABEL_NUM_CTX):
                if rater.on_gpu() is False:
                    self.stop.append(f"{rater.model} runs on the CPU only, too slow to label")
                    raise StopLabelling(self.stop[0])
            elif rater.timed_out:
                self.load_timed_out = True
                self.stop.append(f"the vision model did not load within {FIRST_ASK_TIMEOUT}s")
                raise StopLabelling(self.stop[0])
            else:
                self.cold = True  # the load request was refused: the call loads it, as before

    def ready(self) -> bool:
        """Whether calls can go out now: the model answers (:meth:`usable`) and an Ollama model
        is loaded on a GPU. Checked before work that only the calls make worth doing (the HUD
        map top-up's discovery); :attr:`stop` says why not."""
        if not self.usable():
            return False
        try:
            self._warm()
        except StopLabelling:
            return False
        return True

    def ask(
        self, prompt: str, jpegs: list[bytes], schema: dict[str, Any], num_predict: int = 500
    ) -> dict[str, Any] | None:
        """One call: the reply dict or None. Raises :class:`SkipCall` when it timed out, and
        :class:`StopLabelling` when no more calls should go out (after
        :data:`MAX_TIMEOUTS_IN_A_ROW` timeouts in a row too)."""
        rater = self.rater
        if self.in_a_row >= MAX_TIMEOUTS_IN_A_ROW:
            self._note_timeout()  # this step gets no answer either
            raise StopLabelling(f"{self.in_a_row} calls in a row ran out of their time")
        try:
            self._warm()
        except StopLabelling:
            if self.load_timed_out:
                self._note_timeout()
            raise
        cold, self.cold = self.cold, False  # this call also loads the model
        if cold:
            timeout: float = FIRST_ASK_TIMEOUT
        else:
            if not self.deadline:
                self.deadline.append(time.monotonic() + self.budget)
            left = self.deadline[0] - time.monotonic()
            if left < MIN_ASK:
                raise StopLabelling(f"the {self.budget:.0f}s for the vision model are spent")
            timeout = min(ASK_TIMEOUT, left)
        reply = rater.describe(
            prompt,
            jpegs,
            schema,
            num_ctx=LABEL_NUM_CTX,
            num_predict=num_predict,
            temperature=0.0,
            timeout=timeout,
        )
        if reply is None and getattr(rater, "timed_out", False) is True:
            if not cold and timeout < ASK_TIMEOUT:  # cut short by the budget: a slow model,
                # not a stalled one (no timeout recorded)
                raise StopLabelling(f"the {self.budget:.0f}s for the vision model are spent")
            self._note_timeout()
            self.in_a_row += 1
            if self.in_a_row >= MAX_TIMEOUTS_IN_A_ROW:
                raise StopLabelling(f"{self.in_a_row} calls in a row ran out of their time")
            raise SkipCall(f"a call ran out of its {timeout:.0f}s")
        if reply is not None:
            self.in_a_row = 0
        return reply

    def release(self) -> None:
        """Free an Ollama model after the last call of a game (a hosted one stays); a budget
        handed on (:meth:`carry_over`) ends with it."""
        self.carry = None
        if self.ollama:
            self.rater.unload()


def make_labeler(rater: Any, calls: VisionCalls | None = None) -> Labeler:
    """A :data:`Labeler` for ``discover_regions`` that asks the shared vision client
    ``rater`` (:class:`cutpoint.vision.VisionRater`) through ``calls`` (a new
    :class:`VisionCalls` when None; the vision HUD map shares one with it).

    It asks nothing, and gives no labels, when the model is not there (see
    :class:`VisionCalls`) or with too little free memory (a WARNING). The rules then decide
    alone. The calls of one game share :data:`LABEL_BUDGET` (with the HUD map's, when it ran
    first); one that times out is skipped and :data:`MAX_TIMEOUTS_IN_A_ROW` in a row end the
    labelling (an INFO line); the labels so far are kept. The model is freed after the last call unless it is hosted.
    """
    calls = calls or VisionCalls(rater)

    def label(
        proposals: list[dict[str, Any]], frames: list[dict[str, Any]], frame_dir: Path
    ) -> dict[str, dict[str, str]]:
        if not candidates(proposals):
            calls.release()  # loaded for the HUD map: freed all the same
            return {}
        if not calls.usable():
            return {}
        calls.begin(frame_dir, LABEL_BUDGET)  # each game has its own budget
        calls.step = "feed labels"
        progress.update(detail="labelling HUD regions with the vision model")
        try:
            labels = label_proposals(proposals, frames, frame_dir, calls.ask, model_key(rater))
        except LowMemoryError as err:
            logger.warning("Feed labels skipped, the rules decide: %s", err)
            return {}
        finally:
            calls.release()
        logger.info(
            "Feed labels (%s): %s",
            model_key(rater),
            ", ".join(f"{n} {v['label']}" for n, v in labels.items()) or "none",
        )
        return labels

    return label
