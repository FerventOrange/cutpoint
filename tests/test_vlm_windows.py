"""VLM window prompts: the gaming prompt carries the same media blocks as the action-cam
prompt, which the project's activity profile words."""

from __future__ import annotations

import json
import re
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import HOP, SLED
from cutpoint import activity, cache, paths
from cutpoint.events import vlm_windows as vw
from cutpoint.events.common import WAV_SR, AudioPart, Source, layer_cache_path
from cutpoint.events.regions import load_preset
from hud_fixtures import verbfeed, write_preset


def _source(tmp_path: Path) -> Source:
    wav = tmp_path / "audio.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(WAV_SR)
        w.writeframes((np.ones(WAV_SR * 30, dtype="<i2") * 1000).tobytes())
    return Source(tmp_path / "game.mp4", 30.0, tmp_path, [AudioPart(0.0, wav, 30.0)])


def test_a_reply_keeps_at_most_max_events():
    """#1733: a provider that cannot hold maxItems may send more events; the rest are left
    out, and events without words do not count."""
    events = [{"t": 0, "what": ""}] + [{"t": i, "what": f"e{i}"} for i in range(15)]
    out = vw.parse_reply({"events": events})
    assert out is not None
    assert [e["what"] for e in out["events"]] == [f"e{i}" for i in range(vw.MAX_EVENTS)]
    assert vw.RESPONSE_SCHEMA["properties"]["events"]["maxItems"] == vw.MAX_EVENTS == 10


def test_build_messages_uses_media_content(tmp_path: Path):
    src = _source(tmp_path)
    win = vw.Window(src.path.name, 5.0, 20.0, 1.0, ["seed"])
    frames = [b"jpg1", b"jpg2", b"jpg3"]
    lines = [{"name": src.name, "start": 6.0, "end": 8.0, "text": "nice shot"}]
    events = [{"kind": "audio", "t": 7.0, "label": "Laughter", "confidence": 0.9}]
    params = vw.VlmParams()
    game = vw.game_prompt("boxfeed", None)
    msgs = vw.build_messages(src, win, frames, params, game, lines, events)
    assert [m["role"] for m in msgs] == ["user"]  # no system prompt
    content = msgs[0]["content"]
    text = "\n".join(c.get("text", "") for c in content)
    assert {c["type"] for c in content} == {"text", "image"}  # no audio part
    assert "nice shot" in text and "Laughter" in text


def test_select_windows_quiet_logs_counts_at_debug_only(tmp_path: Path, caplog):
    src = _source(tmp_path)
    with caplog.at_level("INFO"):
        vw.select_windows([src], [], {}, vw.VlmParams(), quiet=True)
    assert "VLM windows" not in caplog.text
    with caplog.at_level("INFO"):
        vw.select_windows([src], [], {}, vw.VlmParams())
    assert "VLM windows" in caplog.text


@pytest.mark.parametrize(
    ("at", "forced"),
    [
        (10.0, (12.0, 16.0)),  # inside the seed window 7-22
        (14.0, (5.0, 13.0)),  # overlapping the seed window 11-26 at its start
    ],
)
def test_a_forced_window_stays_exact(tmp_path: Path, at, forced):
    """#1739: a --window-at window is never merged with a seed window, so the model sees
    only the stretch asked for; the seed window stays as it is."""
    src = _source(tmp_path)
    kill = {"kind": "ocr", "type": "multikill", "t": at, "text": "x"}
    params = vw.VlmParams(forced=(("game.mp4", *forced),))
    got = vw.select_windows([src], [], {str(src.path): [kill]}, params, quiet=True)
    spans = {(w.start, w.end): w.reasons for w in got}
    assert spans[forced] == [f"forced game.mp4@{forced[0]:g}-{forced[1]:g}"]
    assert spans[(at - 3.0, at + 12.0)] == ["ocr:x"]
    assert len(got) == 2


# -- live play (#1739): the combat reply says whether the window shows live play, and the
# events of a window that does not are clamped to hype 1 in code

NON_PLAY_REPLY: dict[str, Any] = {
    "events": [
        {"t": 1.0, "what": "angry talk on the loadout screen", "funny": 4, "hype": 6},
        {"t": 5.0, "what": "a kill listed in the feed", "funny": 0, "hype": 3},
        {"t": 9.0, "what": "waiting", "funny": 0, "hype": 1},
    ],
    "summary": "The player picks a loadout while the team argues.",
    "live_play": False,
    "funny_score": 4,
    "highlight_score": 6,
    "label": "loadout argument",
}


def test_the_combat_reply_asks_for_live_play(tmp_path: Path):
    schema = vw.RESPONSE_SCHEMA_PLAY
    assert schema["properties"]["live_play"] == {"type": "boolean"}
    assert "live_play" in schema["required"]
    keys = list(schema["properties"])
    assert keys.index("summary") < keys.index("live_play") < keys.index("funny_score")
    assert set(keys) - {"live_play"} == set(vw.RESPONSE_SCHEMA["properties"])
    assert "live_play" not in vw.RESPONSE_SCHEMA["properties"]  # the base of the others
    assert "live_play" not in vw.RESPONSE_SCHEMA_ACTION_CAM["properties"]
    combat = _prompt_text(tmp_path, vw.game_prompt("some-game", None, combat=True))
    assert vw.LIVE_PLAY_COMBAT in combat and '"live_play": bool' in combat
    assert vw.NON_PLAY_COMBAT in combat  # the line stays
    rule = vw.LIVE_PLAY_COMBAT.lower()
    for screen in ("menu", "loadout", "spawn select", "death", "spectator", "vote", "replay"):
        assert screen in rule, screen


def test_the_neutral_reply_asks_for_live_play_too(tmp_path: Path):
    schema = vw.RESPONSE_SCHEMA_PLAY
    assert schema["properties"]["live_play"] == {"type": "boolean"}
    assert "live_play" in schema["required"]
    keys = list(schema["properties"])
    assert keys.index("summary") < keys.index("live_play") < keys.index("funny_score")
    for game in (None, vw.game_prompt("some-game", None)):
        neutral = _prompt_text(tmp_path, game)
        assert vw.LIVE_PLAY_NEUTRAL in neutral and '"live_play": bool' in neutral
        assert vw.LIVE_PLAY_COMBAT not in neutral and vw.NON_PLAY_COMBAT not in neutral
    rule = vw.LIVE_PLAY_NEUTRAL.lower()
    for screen in ("menu", "loadout", "spawn select", "spectator", "vote", "map", "loading"):
        assert screen in rule, screen
    for screen in ("scoreboard", "replay", "cutscene"):
        assert screen in rule, screen


@pytest.mark.parametrize(
    ("said", "kept"),
    [(False, False), (True, True), ("false", None), (0, None), (None, None), ("missing", None)],
)
def test_parse_reply_keeps_only_a_boolean_live_play(said, kept):
    data = {**NON_PLAY_REPLY}
    if said == "missing":
        del data["live_play"]
    else:
        data["live_play"] = said
    out = vw.parse_reply(data)
    assert out is not None and out.get("live_play") == kept
    assert ("live_play" in out) == (kept is not None)


@pytest.mark.parametrize(
    ("funny", "highlight", "capped"),
    [
        (4, 6, 4),  # capped at its funny score
        (0, 6, 1),  # nothing funny: capped at 1
        (8, 9, 8),  # a funny non-play window keeps its funny-based score
        (7, 7, None),  # already within the cap: as given, no highlight_before
    ],
)
def test_a_non_play_window_is_clamped_and_funny_stays(funny, highlight, capped):
    parsed = vw.parse_reply({**NON_PLAY_REPLY, "funny_score": funny, "highlight_score": highlight})
    assert parsed is not None
    out = vw.clamp_non_play(parsed)
    assert [e["hype"] for e in out["events"]] == [1, 1, 1]
    assert [e["funny"] for e in out["events"]] == [4, 0, 0]
    assert out["clamped"] == 2 and out["live_play"] is False and out["funny_score"] == funny
    if capped is None:
        assert out["highlight_score"] == highlight and "highlight_before" not in out
    else:
        assert out["highlight_score"] == capped and out["highlight_before"] == highlight


@pytest.mark.parametrize("live", [True, "missing"])
def test_a_live_or_unsaid_window_is_not_clamped(live):
    data = {**NON_PLAY_REPLY, "live_play": live}
    if live == "missing":
        del data["live_play"]
    parsed = vw.parse_reply(data)
    assert parsed is not None
    out = vw.clamp_non_play(parsed)
    assert out == parsed and "clamped" not in out and "highlight_before" not in out
    assert [e["hype"] for e in out["events"]] == [6, 3, 1] and out["highlight_score"] == 6


def test_a_window_label_keeps_every_script():
    """#1745: the label becomes the clip's; another script left nothing of it."""
    parsed = vw.parse_reply({**NON_PLAY_REPLY, "label": "\u6771\u4eac Caf\u00e9 Win!"})
    assert parsed is not None and parsed["label"] == "\u6771\u4eac-caf\u00e9-win"


class _Rater:
    last_prompt_tokens = 1
    timed_out = False

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply, self.schemas = reply, []

    def describe(self, prompt: str, images: Any, schema: Any, **_kw: Any) -> Any:
        self.schemas.append(schema)
        return self.reply


def test_a_forced_non_play_window_is_clamped_and_recorded(tmp_path: Path, monkeypatch, caplog):
    """A --window-at window stays exact and is clamped like any other: the clamp is about
    what the window shows, not its bounds."""
    src = _source(tmp_path)
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: [b"jpg"])
    params = vw.VlmParams(forced=(("game.mp4", 12.0, 16.0),))
    (win,) = vw.select_windows([src], [], {}, params, quiet=True)
    assert (win.start, win.end) == (12.0, 16.0)
    rater = _Rater(NON_PLAY_REPLY)
    combat = vw.game_prompt("some-game", None, combat=True)
    results, stats = vw.describe_windows(
        rater, {str(src.path): src}, [win], params, {str(src.path): combat}, [], {}
    )
    assert rater.schemas == [vw.RESPONSE_SCHEMA_PLAY] and stats["ok"] == 1
    (rec,) = results
    assert rec["live_play"] is False and rec["clamped"] == 2
    assert rec["highlight_score"] == 4 and rec["highlight_before"] == 6
    events = vw.windows_to_events(results)
    assert [e["hype"] for e in events] == [1, 1, 1] and [e["funny"] for e in events] == [4, 0, 0]
    with caplog.at_level("INFO"):
        vw.log_non_play(results)
    assert "game.mp4: 1 window(s) not live play, 2 event(s) clamped to hype 1" in caplog.text
    # the cache keeps the reply as it came; a cached run clamps it again on the way out
    store = cache.load_json(layer_cache_path(src.cdir, "vlm", params.key(combat)))
    stored = store["windows"][win.key]
    assert [e["hype"] for e in stored["events"]] == [6, 3, 1]
    assert stored["highlight_score"] == 6 and stored["live_play"] is False
    assert "clamped" not in stored and "highlight_before" not in stored
    again, _ = vw.describe_windows(
        None, {str(src.path): src}, [win], params, {str(src.path): combat}, [], {}
    )
    assert vw.windows_to_events(again) == events
    assert again[0]["highlight_score"] == 4 and again[0]["clamped"] == 2


@pytest.mark.parametrize("generic", [True, False])
@pytest.mark.parametrize("live", [False, True])
def test_a_neutral_non_play_window_is_clamped_fresh_and_cached(
    tmp_path: Path, monkeypatch, live, generic
):
    """A neutral window's live_play false clamps its events like a combat one, fresh and on a
    cache hit; true keeps the reply as it came (#1795)."""
    src = _source(tmp_path)
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: [b"jpg"])
    win = vw.Window(str(src.path), 0.0, 15.0, 1.0, ["s"])
    rater = _Rater({**NON_PLAY_REPLY, "live_play": live})
    sources = {str(src.path): src}
    prompts = {} if generic else {str(src.path): vw.game_prompt("some-game", None)}
    params = vw.VlmParams()
    results, _ = vw.describe_windows(rater, sources, [win], params, prompts, [], {})
    assert rater.schemas == [vw.RESPONSE_SCHEMA_PLAY]
    again, _ = vw.describe_windows(None, sources, [win], params, prompts, [], {})
    for got in (results, again):
        (rec,) = got
        events = vw.windows_to_events(got)
        assert rec["live_play"] is live
        if live:
            assert [e["hype"] for e in events] == [6, 3, 1] and rec["highlight_score"] == 6
            assert "clamped" not in rec and "highlight_before" not in rec
        else:
            assert [e["hype"] for e in events] == [1, 1, 1]
            assert [e["funny"] for e in events] == [4, 0, 0]
            assert rec["clamped"] == 2 and rec["highlight_score"] == 4
            assert rec["highlight_before"] == 6
    store = cache.load_json(layer_cache_path(src.cdir, "vlm", params.key()))
    stored = store["windows"][win.key]
    assert [e["hype"] for e in stored["events"]] == [6, 3, 1] and stored["live_play"] is live
    assert "clamped" not in stored


def test_a_non_gameplay_source_is_not_asked_or_clamped(tmp_path: Path, monkeypatch):
    """play=False: the reply is the one before #1795 and the prompt is footage-neutral (#1796), a stored live_play false is
    not clamped, and the cache key is the one a gameplay source's windows are not stored under."""
    src = _source(tmp_path)
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: [b"jpg"])
    win = vw.Window(str(src.path), 0.0, 15.0, 1.0, ["s"])
    other = vw.game_prompt("some-game", None, play=False)
    gameplay = vw.game_prompt("some-game", None)
    assert other.play is False and gameplay.play is True
    assert vw.game_prompt("some-game", None, combat=True, play=False).play  # combat is play
    text = _prompt_text(tmp_path, other)
    assert "live_play" not in text and vw.LIVE_PLAY_NEUTRAL not in text
    params = vw.VlmParams()
    assert params.key(other) != params.key(gameplay)
    assert params.key(other)["prompt"] == vw.NO_PLAY_PROMPT_VERSION == 10
    assert params.key(other) == {**V5_KEY, "prompt": 10}  # not 8 (before) nor 9 (gameplay)
    assert params.key(gameplay)["prompt"] == vw.PROMPT_VERSION == 9
    rater = _Rater({**NON_PLAY_REPLY})  # a reply that says live_play false anyway
    sources, prompts = {str(src.path): src}, {str(src.path): other}
    results, _ = vw.describe_windows(rater, sources, [win], params, prompts, [], {})
    assert rater.schemas == [vw.RESPONSE_SCHEMA]
    again, _ = vw.describe_windows(None, sources, [win], params, prompts, [], {})
    for got in (results, again):
        assert "live_play" not in got[0] and "clamped" not in got[0]
        assert [e["hype"] for e in vw.windows_to_events(got)] == [6, 3, 1]
    store = cache.load_json(layer_cache_path(src.cdir, "vlm", params.key(other)))
    assert store["windows"][win.key]["highlight_score"] == 6
    stored = {**store["windows"][win.key], "live_play": False}  # a stored one: still not clamped
    store["windows"][win.key] = stored
    cache.save_json(layer_cache_path(src.cdir, "vlm", params.key(other)), store)
    cached, _ = vw.describe_windows(None, sources, [win], params, prompts, [], {})
    assert "clamped" not in cached[0] and cached[0]["highlight_score"] == 6


def test_the_action_cam_prompt_has_no_live_play(tmp_path: Path, monkeypatch):
    """Prompts outside gameplay are unchanged: no live_play in the action-cam reply or text,
    and a window it describes is never clamped."""
    assert "live_play" not in vw.RESPONSE_SCHEMA_ACTION_CAM["properties"]
    src = _source(tmp_path)
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: [b"jpg"])
    win = vw.Window(str(src.path), 0.0, 15.0, 1.0, ["s"])
    params = vw.VlmParams(action_cam=vw.default_wording())
    msgs = vw.build_messages(src, win, [], params, None, [], [])
    assert "live_play" not in json.dumps(msgs)
    rater = _Rater({**NON_PLAY_REPLY, "tags": {}})
    results, _ = vw.describe_windows(rater, {str(src.path): src}, [win], params, {}, [], {})
    assert rater.schemas == [vw.RESPONSE_SCHEMA_ACTION_CAM]
    assert "live_play" not in results[0] and "clamped" not in results[0]
    assert [e["hype"] for e in vw.windows_to_events(results)] == [6, 3, 1]


def test_hints_kill_says_whose_kill():
    def hint(**fields):
        ev = {"kind": "ocr", "type": "kill", "verb": "kill", "text": "a > b", "t": 5.0, **fields}
        return vw._hints([ev], 0.0, 10.0)

    assert hint(player_death=True).endswith("a > b (the PLAYER died)")
    assert hint(player_kill=True).endswith("a > b (the PLAYER's kill)")
    assert hint(player_kill=True, player_death=True).endswith(
        "a > b (the PLAYER killed themselves)"
    )
    assert hint().endswith("a > b")


# -- game_prompt: user presets are installed (trusted), project ones are custom --
def _gp(game: str, preset) -> dict:
    return vw.VlmParams().key(vw.game_prompt(game, preset))


def test_gp_user_preset_never_custom(tmp_path, home):
    write_preset(paths.presets_dir(), verbfeed())
    assert "gp" not in _gp("verbfeed", load_preset("verbfeed"))


def test_gp_project_copy_compared_to_user_preset(tmp_path, home):
    write_preset(paths.presets_dir(), verbfeed())
    proj = tmp_path / "proj"
    same = write_preset(proj / "hud_presets", verbfeed())
    assert "gp" not in _gp("verbfeed", load_preset("verbfeed", proj))
    same.unlink()
    write_preset(proj / "hud_presets", {k: v for k, v in verbfeed().items() if k != "hype"})
    assert "gp" in _gp("verbfeed", load_preset("verbfeed", proj))


def test_gp_reference_is_the_user_preset(tmp_path, home):
    write_preset(paths.presets_dir(), verbfeed())
    proj = tmp_path / "proj"
    write_preset(proj / "hud_presets", verbfeed())
    assert "gp" not in _gp("verbfeed", load_preset("verbfeed", proj))
    write_preset(proj / "hud_presets", verbfeed(view="side-on"))
    assert "gp" in _gp("verbfeed", load_preset("verbfeed", proj))


def _wording(raw: dict) -> vw.ActionCamWording:
    return vw.action_cam_wording(activity.prompts(activity.full(activity.validate(raw))))


def test_action_cam_windows_cache_under_the_action_cam_key():
    key = vw.VlmParams(action_cam=vw.default_wording()).key()
    assert key["action_cam"] == vw.ACTION_CAM_PROMPT_VERSION == 2  # 2: #1085 A164
    assert key["aw"] == vw.default_wording().key() and len(key["aw"]) == 8  # always hashed
    assert "action_cam" not in vw.VlmParams().key()
    assert vw.VlmParams(action_cam=_wording(HOP)).key() == key  # the floor's wording too
    sled = vw.VlmParams(action_cam=_wording(SLED)).key()
    assert sled["aw"] != key["aw"]  # each wording describes its windows apart
    assert {k: v for k, v in sled.items() if k != "aw"} == {
        k: v for k, v in key.items() if k != "aw"
    }


def _action_cam_texts(tmp_path: Path, wording: vw.ActionCamWording | None) -> list[str]:
    src = _source(tmp_path)
    win = vw.Window(src.path.name, 5.0, 20.0, 1.0, [])
    params = vw.VlmParams(action_cam=wording or vw.default_wording())
    msgs = vw.build_messages(src, win, [], params, None, [], [])
    return [c["text"] for c in msgs[0]["content"] if c["type"] == "text"]


def test_the_default_wording_is_the_floors_with_the_same_tags(tmp_path: Path):
    texts = _action_cam_texts(tmp_path, None)
    assert texts[0].startswith(
        "This is a 15-second window of a first-person action-cam recording (helmet, chest "
        "or handlebar mount), starting at 00:00:05.0 in game.mp4."
    )
    text = "\n".join(texts)
    words = re.sub(rf"\b({'|'.join(vw.ACTION_CAM_TAGS)})\b", "", text)  # but the tag keys
    for word in ("ski", "powder", "groomed", "transit", "lodge", "GoPro"):
        assert word not in words, word
    for tag in vw.ACTION_CAM_TAGS:  # the stored tag keys stay the same for every activity
        assert re.search(rf"\b{tag}\b", text), tag
    assert "a highlight edit" in text
    assert "spray (spray of snow, water, dirt or sand thrown up by a hard turn or landing)" in text
    assert _action_cam_texts(tmp_path, _wording(HOP)) == texts


def test_a_profile_words_the_window_prompt(tmp_path: Path):
    text = "\n".join(_action_cam_texts(tmp_path, _wording(SLED)))
    assert "a sledding highlight edit" in text and "transit (on a cable car)" in text
    assert (
        "spray (spray of snow, water, dirt or sand thrown up by a hard turn or landing)" in text
    )  # the floor's


# -- #596: the generic prompt asks about kills only for footage with kills --
COMBAT_WORDS = re.compile(
    r"\b(kill\w*|teamkill\w*|enem\w*|headshot\w*|clutch\w*|weapon\w*|gun\w*|shoot\w*|"
    r"shot|frag\w*|combat|death\w*|die[sd]?|respawn\w*|ammo|sniper\w*|fight\w*|round\w*)\b",
    re.IGNORECASE,
)


def _prompt_text(tmp_path: Path, game: vw.GamePrompt | None) -> str:
    src = _source(tmp_path)
    win = vw.Window(src.path.name, 5.0, 20.0, 1.0, [])
    msgs = vw.build_messages(src, win, [], vw.VlmParams(), game, [], [])
    return "\n".join(c.get("text", "") for c in msgs[0]["content"])


def test_neutral_prompt_has_no_combat_words(tmp_path: Path):
    for game in (None, vw.game_prompt(None, None), vw.game_prompt("peak", None)):
        text = _prompt_text(tmp_path, game)
        assert not COMBAT_WORDS.findall(text), COMBAT_WORDS.findall(text)
        assert vw.HYPE_NEUTRAL in text and vw.FUNNY_NEUTRAL in text
    assert COMBAT_WORDS.findall(_prompt_text(tmp_path, vw.game_prompt(None, None, True)))


def test_combat_prompt_keeps_the_kill_wording(tmp_path: Path):
    text = _prompt_text(tmp_path, vw.game_prompt("some-game", None, combat=True))
    assert vw.DESCRIBE_COMBAT in text and vw.HYPE_COMBAT in text and vw.FUNNY_COMBAT in text
    assert "who kills whom" in text and "a single ordinary kill" in text


def test_combat_prompt_keeps_non_play_screens_at_0_1(tmp_path: Path):
    """#1739: death screens are in the 0-1 list, and the line after the hype rubric (a preset's
    own too) keeps a non-play screen's events at 0-1 whatever kills the hints list; the
    neutral prompt, which has no kills, does not get it."""
    assert "death screens" in vw.HYPE_COMBAT.split("; 3-4")[0]
    for gp in (
        vw.game_prompt("some-game", None, combat=True),
        replace(vw.game_prompt("some-game", None, combat=True), hype="  hype: own line\n"),
    ):
        text = _prompt_text(tmp_path, gp)
        assert gp.hype + vw.NON_PLAY_COMBAT + vw.FUNNY_COMBAT in text
    rule = vw.NON_PLAY_COMBAT.lower()
    for screen in ("menu", "loadout", "spawn select", "death screen", "scoreboard", "replay"):
        assert screen in rule, screen
    assert "hype 0-1" in rule and "hints" in rule
    assert "or people talk" in rule and "can still raise funny" in rule
    assert (
        "replaces the live view" in rule and "over live play is not" in rule
    )  # live score bars and kill feeds keep their kills
    assert vw.NON_PLAY_COMBAT not in _prompt_text(tmp_path, vw.game_prompt("some-game", None))


def test_has_kills_from_ocr_events_or_preset_kill_words(tmp_path: Path, home):
    ocr = {"kind": "ocr", "t": 1.0, "text": "a > b"}
    assert not vw.has_kills(None, [])
    assert not vw.has_kills(None, [{"kind": "audio", "label": "Laughter", "t": 1.0}])
    assert not vw.has_kills(None, [{**ocr, "type": "banner"}])
    assert vw.has_kills(None, [{**ocr, "type": "kill"}])
    assert vw.has_kills(None, [{**ocr, "type": "multikill"}])
    write_preset(paths.presets_dir(), verbfeed())  # its feed lists kill words
    assert vw.has_kills(load_preset("verbfeed"), [])
    bare = {k: v for k, v in verbfeed(game="bare").items() if k != "feed"}
    write_preset(paths.presets_dir(), bare)
    assert not vw.has_kills(load_preset("bare"), [])


# The key main (1360d43, prompt version 5) made for the default params, before #596.
V5_KEY = {"frames": 14, "h": 606, "transcript": True, "hints": True, "prompt": 5, "model": ""}


def test_both_game_prompts_are_re_keyed_apart():
    """#1085 A164: the prompts no longer ask for audio, so both variants are described again,
    under numbers they never shared (combat 7, neutral 8); #1222 moved combat to 9, #1739 to 11, #1795 neutral to 9
    (10 had the non-play line without ``live_play``; it was never released)."""
    combat = vw.VlmParams().key(vw.game_prompt("some-game", None, combat=True))
    neutral = vw.VlmParams().key(vw.game_prompt("some-game", None))
    assert json.dumps(combat) == json.dumps({**V5_KEY, "prompt": 11})
    assert vw.COMBAT_PROMPT_VERSION == 11
    assert neutral == {**V5_KEY, "prompt": 9} and neutral != combat
    assert neutral["prompt"] == vw.PROMPT_VERSION == 9
    assert neutral == vw.VlmParams().key()  # no prompt: the neutral one


def test_vision_prompts_name_no_game_screens():
    """#1222: the combat hype line, the rating, HUD map and feed label prompts name no game."""
    from cutpoint import vision  # noqa: PLC0415
    from cutpoint.events import feed_labels, hud_map  # noqa: PLC0415

    texts = {
        "combat hype": vw.HYPE_COMBAT + vw.NON_PLAY_COMBAT,
        "rating": vision._PROMPT + vision._RETRY_PROMPT,
        "speech rating": vision._PROMPT_SPEECH + vision._RETRY_PROMPT_SPEECH,
        "hud map": hud_map._PROMPT + "".join(hud_map._WANTED_DEFS.values()) + hud_map._IGNORE_DEFS,
        "feed labels": feed_labels._PROMPT,
    }
    for name, text in texts.items():
        for word in (
            "hangar",
            "killcam",
            "respawn",
            "vehicle",
            "driving",
            "lobby",
            "garage",
            "operator",
        ):
            assert word not in text.lower(), (name, word)


@pytest.mark.parametrize("combat", [True, False])
def test_game_prompts_ask_for_no_audio(combat):
    """#1085 A164: no audio is sent, so no prompt asks the model to listen to it."""
    src = Source(Path("a.mp4"), 60.0, Path(), [])
    win = vw.Window("a.mp4", 0.0, 15.0, 1.0, [])
    game = vw.game_prompt("some-game", None, combat=combat)
    for params in (vw.VlmParams(), vw.VlmParams(action_cam=vw.default_wording())):
        msgs = vw.build_messages(src, win, [], params, game, [], [])
        parts = [p for m in msgs for p in m["content"] if p.get("type") == "text"]
        text = " ".join(p["text"] for p in parts).lower()
        assert "listen" not in text and "audio says" not in text
        assert "no audio is sent" in text
        assert "transcript and detector hints for laughter" in text


def test_the_default_key_is_pinned_byte_for_byte():
    """Selection and request settings moved to module constants (#1085 A32); the key of the
    default params must not change, or every cached window is described again."""
    key = {"frames": 14, "h": 606, "transcript": True, "hints": True, "prompt": 9, "model": ""}
    assert json.dumps(vw.VlmParams().key()) == json.dumps(key)


def test_action_cam_keys_keep_the_generic_version_they_were_cached_with():
    params = vw.VlmParams(action_cam=vw.default_wording())
    assert params.key()["prompt"] == vw.ACTION_CAM_BASE_PROMPT == 5
    aw = vw.default_wording().key()
    assert params.key() == {**V5_KEY, "action_cam": vw.ACTION_CAM_PROMPT_VERSION, "aw": aw}
    assert params.key(vw.game_prompt(None, None, combat=True)) == params.key()


def test_combat_prompt_from_a_project_preset_keeps_the_custom_hash(tmp_path, home):
    write_preset(paths.presets_dir(), verbfeed())
    proj = tmp_path / "proj"
    write_preset(proj / "hud_presets", verbfeed(view="side-on"))
    gp = vw.game_prompt("verbfeed", load_preset("verbfeed", proj), combat=True)
    assert gp.custom and gp.combat and gp.view == "side-on"
    key = vw.VlmParams().key(gp)
    assert "gp" in key and "combat" not in key and key["prompt"] == vw.COMBAT_PROMPT_VERSION


def test_events_txt_names_the_vision_model(tmp_path: Path):
    from cutpoint.events import report  # noqa: PLC0415

    def header(settings: dict) -> str:
        _, tpath = report.write_outputs(tmp_path, ["a.mp4"], [], [], [], settings, {}, {})
        return tpath.read_text(encoding="utf-8").splitlines()[2]

    assert header({"vlm": {"model": "qwen3.5:9b"}}) == (
        "# VLM WINDOW = qwen3.5:9b summary of a window (hl = highlight 0-10);"
    )
    assert header({"vlm": {"model": "anthropic:claude-sonnet"}}).startswith(
        "# VLM WINDOW = anthropic:claude-sonnet summary"
    )
    assert header({}) == "# VLM WINDOW = Vision model summary of a window (hl = highlight 0-10);"
    assert "Omni" not in header({})


# --------------------------------------------------------------------------- --context (#1068)
def _window_texts(tmp_path: Path, params: vw.VlmParams) -> list[str]:
    src = _source(tmp_path)
    win = vw.Window(src.path.name, 5.0, 20.0, 1.0, [])
    lines = [{"name": src.name, "start": 6.0, "end": 8.0, "text": "nice shot"}]
    msgs = vw.build_messages(src, win, [b"j"], params, vw.game_prompt("boxfeed", None), lines, [])
    return [c["text"] for c in msgs[0]["content"] if c["type"] == "text"]


def test_the_vlm_key_changes_only_with_context_words():
    plain = vw.VlmParams().key()
    assert vw.VlmParams(context=None).key() == plain
    assert "uc" not in plain
    hinted = vw.VlmParams(context="chest mount").key()
    assert hinted["uc"] and {k: v for k, v in hinted.items() if k != "uc"} == plain
    assert vw.VlmParams(context="lake").key()["uc"] != hinted["uc"]
    cam = vw.default_wording()
    assert "uc" not in vw.VlmParams(action_cam=cam).key()
    assert "uc" in vw.VlmParams(action_cam=cam, context="x").key()


@pytest.mark.parametrize("cam", [False, True])
def test_the_window_prompts_carry_the_context_once_before_the_reply_format(tmp_path, cam):
    wording = vw.default_wording() if cam else None
    plain = _window_texts(tmp_path, vw.VlmParams(action_cam=wording))
    blank = _window_texts(tmp_path, vw.VlmParams(action_cam=wording, context=" "))
    assert blank == plain
    texts = _window_texts(tmp_path, vw.VlmParams(action_cam=wording, context="a <b>river"))
    assert len(texts) == len(plain) + 1  # one block more
    joined = "\n".join(texts)
    assert joined.count("<description>") == 1 and "a briver" in joined
    assert "Reply with JSON only" in texts[-1] and "<description>" not in texts[-1]
    assert texts[-1] == plain[-1]  # the reply-format instruction stays last, unchanged


def test_a_non_gameplay_prompt_names_no_game(tmp_path: Path):
    text = _prompt_text(tmp_path, vw.game_prompt("some-game", None, play=False))
    low = text.lower().replace("game.mp4", "file.mp4")
    for word in ("game", "player", "voice chat", "friends", "live_play", "level or match", "hud"):
        assert word not in low, word
    assert "window of a recording, starting at" in text
    assert vw.DESCRIBE_FOOTAGE in text and vw.HYPE_FOOTAGE in text and vw.FUNNY_NEUTRAL in text
    assert "its audio track" in text and "highlight_score" in text
    gameplay = _prompt_text(tmp_path, vw.game_prompt("some-game", None))
    assert vw.DESCRIBE_NEUTRAL in gameplay and vw.HYPE_NEUTRAL in gameplay


def test_a_non_gameplay_prompt_keeps_a_custom_hype(tmp_path: Path):
    custom = "  hype: 0-1 dull; 8-10 great.\n"
    gp = vw.GamePrompt("Some Game", view="first-person", hype=custom, play=False)
    text = _prompt_text(tmp_path, gp)
    assert custom in text and vw.HYPE_FOOTAGE not in text
    assert "first-person" not in text and "Some Game" not in text
