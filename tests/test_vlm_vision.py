"""The events VLM layer describes windows through the shared vision client (cutpoint.vision)."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest
import requests

from conftest import set_config
from cutpoint import cache, jsonout, vision
from cutpoint.assistant import providers
from cutpoint.events import pipeline
from cutpoint.events import vlm_windows as vw
from cutpoint.events.common import Source, layer_cache_path
from events_fakes import stub_run_events
from vision_helpers import FakeSubscription, Resp, no_ollama

JPEGS = [b"\xff\xd8one", b"\xff\xd8two", b"\xff\xd8three"]
REPLY: dict[str, Any] = {
    "events": [{"t": 4.5, "what": "player gets a kill", "funny": 1, "hype": 6}],
    "summary": "A kill after some banter.",
    "funny_score": 3,
    "highlight_score": 6,
    "label": "Kill After Banter",
}


class Ollama:
    """Fake Ollama: ``/api/tags`` lists qwen3.5:9b; ``/api/chat`` answers with ``replies`` in
    turn (a dict is the reply's JSON content, an exception is raised, a Resp is returned)."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.chats: list[dict[str, Any]] = []
        self.unloads: list[dict[str, Any]] = []

    def get(self, url: str, **_kw: Any) -> Resp:
        assert url.endswith("/api/tags")
        return Resp({"models": [{"name": "qwen3.5:9b", "digest": "d1"}]})

    def post(self, url: str, json: dict[str, Any], **_kw: Any) -> Resp:
        if url.endswith("/api/generate"):  # unload
            self.unloads.append(json)
            return Resp({})
        assert url.endswith("/api/chat")
        self.chats.append(json)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, Resp):
            return reply
        content = reply if isinstance(reply, str) else _dumps(reply)
        return Resp({"message": {"content": content}, "prompt_eval_count": 1234})


def _dumps(data: Any) -> str:
    return json.dumps(data)


@pytest.fixture
def ollama(home, monkeypatch) -> Ollama:
    fake = Ollama()
    monkeypatch.setattr(vision.requests, "get", fake.get)
    monkeypatch.setattr(vision.requests, "post", fake.post)
    return fake


# --------------------------------------------------------------------------- VisionRater.describe


def test_describe_sends_frames_prompt_and_schema_to_ollama(ollama) -> None:
    ollama.replies = [REPLY]
    rater = vision.VisionRater()
    data = rater.describe(
        "describe", JPEGS, vw.RESPONSE_SCHEMA, num_ctx=9000, num_predict=500, temperature=0.0
    )
    assert data == REPLY and rater.last_prompt_tokens == 1234 and rater.used
    (body,) = ollama.chats
    assert body["model"] == "qwen3.5:9b"  # the analyze --vision default
    assert body["format"] == vw.RESPONSE_SCHEMA
    assert body["think"] is False and body["stream"] is False
    assert body["options"] == {"temperature": 0.0, "num_ctx": 9000, "num_predict": 500}
    (msg,) = body["messages"]
    assert msg["role"] == "user" and msg["content"] == "describe"
    assert msg["images"] == [base64.b64encode(j).decode("ascii") for j in JPEGS]


@pytest.mark.parametrize(
    "reply",
    [
        requests.ConnectionError("refused"),
        Resp({"error": "model crashed"}, status=500),
        Resp({"done": True}),  # no message
        "not json at all",
        '{"events": [',  # cut off (done_reason=length)
        "[1, 2]",  # JSON, but not an object
    ],
    ids=["unreachable", "http-error", "no-message", "not-json", "truncated", "array"],
)
def test_describe_failure_gives_none(ollama, reply, caplog) -> None:
    ollama.replies = [reply]
    rater = vision.VisionRater()
    with caplog.at_level(logging.WARNING):
        assert rater.describe("describe", JPEGS, vw.RESPONSE_SCHEMA) is None
    assert rater.last_prompt_tokens in (None, 1234)  # counted when Ollama answered
    assert any("Vision" in r.getMessage() for r in caplog.records)


@pytest.fixture
def hosted(home, monkeypatch) -> FakeSubscription:
    """The Vision role is a hosted subscription the user agreed to; Ollama is never asked."""
    fake = FakeSubscription("Here you go: " + json.dumps(REPLY))
    monkeypatch.setattr(providers, "make", lambda *_a, **_k: fake)
    no_ollama(monkeypatch)
    set_config(
        home,
        vision_assistant={
            "provider": "codex",
            "model": "gpt-x",
            "consent": ["vision-v2:codex@chatgpt.com"],
        },
    )
    return fake


def test_describe_goes_to_the_hosted_vision_role_with_the_schema(hosted) -> None:
    rater = vision.VisionRater()
    assert rater.available()
    assert rater.describe("describe", JPEGS, vw.RESPONSE_SCHEMA) == REPLY
    (msgs,) = hosted.sent
    (kw,) = hosted.kwargs
    assert kw["schema"] == vw.RESPONSE_SCHEMA
    (msg,) = msgs
    # the provider takes no schema (FakeSubscription): the prompt asks for it (#1639)
    text = "describe" + vision.json_only(vw.RESPONSE_SCHEMA)
    assert msg["content"][0] == {"type": "text", "text": text}
    assert [p["data"] for p in msg["content"][1:]] == [base64.b64encode(j).decode() for j in JPEGS]


def test_describe_sends_nothing_to_a_hosted_role_without_consent(hosted, home) -> None:
    set_config(home, vision_assistant={"provider": "codex", "model": "gpt-x", "consent": []})
    rater = vision.VisionRater()
    assert not rater.available()
    assert rater.describe("describe", JPEGS, vw.RESPONSE_SCHEMA) is None
    assert hosted.sent == []


def test_describe_hosted_reply_without_json_gives_none(hosted) -> None:
    hosted.text = "I cannot help with that."
    assert vision.VisionRater().describe("describe", JPEGS, vw.RESPONSE_SCHEMA) is None


# --------------------------------------------------------------------------- vlm_windows requests


def _source(tmp_path: Path) -> Source:
    (tmp_path / "cache").mkdir(exist_ok=True)
    return Source(tmp_path / "game.mp4", 60.0, tmp_path / "cache", [])


def test_vision_request_keeps_text_and_frames_in_order(tmp_path) -> None:
    src = _source(tmp_path)
    win = vw.Window(str(src.path), 5.0, 20.0, 1.0, ["seed"])
    lines = [{"name": src.name, "start": 6.0, "end": 8.0, "text": "nice shot"}]
    events = [{"kind": "audio", "t": 7.0, "label": "Laughter", "confidence": 0.9}]
    msgs = vw.build_messages(src, win, JPEGS, vw.VlmParams(), None, lines, events)
    prompt, images = vw.vision_request(msgs)
    assert images == JPEGS
    assert [m["role"] for m in msgs] == ["user"]
    assert "Frame 1 @ 0.0s: [image 1]" in prompt and "Frame 3 @ 10.0s: [image 3]" in prompt
    assert "nice shot" in prompt  # the transcript and the detected sounds replace the audio
    assert "Laughter" in prompt
    assert prompt.rstrip().endswith('"label": "2-4 word slug"}')


def _describe(tmp_path: Path, monkeypatch, rater: vision.VisionRater, action_cam: bool = False):
    src = _source(tmp_path)
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: list(JPEGS))
    win = vw.Window(str(src.path), 5.0, 20.0, 1.0, ["seed"])
    params = vw.VlmParams(
        model="qwen3.5:9b", action_cam=vw.default_wording() if action_cam else None
    )
    results, stats = vw.describe_windows(rater, {str(src.path): src}, [win], params, {}, [], {})
    return src, params, results, stats


def test_describe_windows_with_the_vision_client(ollama, tmp_path, monkeypatch) -> None:
    ollama.replies = [REPLY]
    src, params, results, stats = _describe(tmp_path, monkeypatch, vision.VisionRater())
    (body,) = ollama.chats
    assert body["format"] == vw.RESPONSE_SCHEMA_PLAY
    # Ollama indents structured output: twice the token budget of a compact reply
    assert body["options"] == {
        "temperature": 0.2,
        "num_ctx": vw.NUM_CTX,
        "num_predict": 2 * vw.MAX_TOKENS,
        "seed": vision.RATING_SEED,
    }
    assert "input_audio" not in json.dumps(body)
    (res,) = results
    assert res["label"] == "kill-after-banter" and res["highlight_score"] == 6  # parse_reply
    assert res["prompt_tokens"] == 1234 and res["frames"] == 3
    assert stats["ok"] == 1 and stats["failed"] == 0
    # cached under the vision model's key
    stored = cache.load_json(layer_cache_path(src.cdir, "vlm", params.key()))
    assert stored["params"]["model"] == "qwen3.5:9b"
    assert stored["windows"]["5.0-20.0"]["summary"] == REPLY["summary"]
    assert stored["windows"]["5.0-20.0"]["seed"] == vision.RATING_SEED
    assert not layer_cache_path(src.cdir, "vlm", vw.VlmParams(model="other").key()).exists()
    # a rerun takes the window from the cache and asks nothing
    _, _, again, stats = _describe(tmp_path, monkeypatch, vision.VisionRater())
    assert stats["cached"] == 1 and len(ollama.chats) == 1 and again[0]["label"] == res["label"]


@pytest.mark.parametrize(
    ("body_extra", "expected", "absent"),
    [({"prompt_eval_count": 321}, "s, 321 tok):", "None"), ({}, "s): hl", "tok")],
)
def test_describe_windows_log_shows_tokens_only_when_known(
    ollama, tmp_path, monkeypatch, caplog, body_extra, expected, absent
) -> None:
    ollama.replies = [Resp({"message": {"content": _dumps(REPLY)}, **body_extra})]
    with caplog.at_level(logging.INFO, logger=vw.logger.name):
        _describe(tmp_path, monkeypatch, vision.VisionRater())
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("VLM ")]
    assert expected in line and absent not in line


def test_describe_windows_action_cam_uses_the_action_cam_schema(
    ollama, tmp_path, monkeypatch
) -> None:
    tags = dict.fromkeys(vw.ACTION_CAM_TAGS, 2) | {"jump_air": 8}
    ollama.replies = [REPLY | {"tags": tags}]
    _, _, (res,), _ = _describe(tmp_path, monkeypatch, vision.VisionRater(), action_cam=True)
    assert ollama.chats[0]["format"] == vw.RESPONSE_SCHEMA_ACTION_CAM
    assert res["tags"]["jump_air"] == 8


def test_describe_windows_retries_once_then_counts_a_failure(ollama, tmp_path, monkeypatch) -> None:
    ollama.replies = [requests.ConnectionError("refused"), "garbage"]
    src, params, results, stats = _describe(tmp_path, monkeypatch, vision.VisionRater())
    assert [c["options"]["temperature"] for c in ollama.chats] == [0.2, 0.0]
    assert results == [] and stats["failed"] == 1 and stats["ok"] == 0
    assert not layer_cache_path(src.cdir, "vlm", params.key()).exists()  # nothing cached


def test_describe_windows_retry_succeeds(ollama, tmp_path, monkeypatch) -> None:
    ollama.replies = ['{"events": [', REPLY]
    _, _, results, stats = _describe(tmp_path, monkeypatch, vision.VisionRater())
    assert len(ollama.chats) == 2 and stats["ok"] == 1 and len(results) == 1


def test_describe_sends_the_seed_it_is_given_to_ollama_and_none_to_a_hosted_role(
    ollama, monkeypatch
) -> None:
    ollama.replies = [REPLY]
    vision.VisionRater().describe("describe", JPEGS, vw.RESPONSE_SCHEMA, seed=7)
    assert ollama.chats[0]["options"]["seed"] == 7


def test_describe_hosted_request_carries_no_seed(hosted) -> None:
    """#1866 is open: a hosted Vision role is asked as before."""
    rater = vision.VisionRater()
    assert rater.describe("describe", JPEGS, vw.RESPONSE_SCHEMA, seed=7) == REPLY
    assert "seed" not in json.dumps(hosted.kwargs, default=str)


OLLAMA_KEY = "ollama@127.0.0.1:11434:qwen3.5:9b"


def _unseeded_cache(src: Source, params: vw.VlmParams, win: vw.Window, **rec: Any) -> None:
    """A description cached before #1871: no ``seed`` in its record."""
    path = layer_cache_path(src.cdir, "vlm", params.key())
    old = {"source": win.source, "start": win.start, "end": win.end, **vw.parse_reply(REPLY)}
    old["transcript_stamp"] = vw.excerpt_key(src, win.start, win.end, params, [])
    cache.save_json(path, {"windows": {win.key: old | rec}, "params": params.key()})


def _one_window(tmp_path: Path, monkeypatch, model: str):
    src = _source(tmp_path)
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: list(JPEGS))
    win = vw.Window(str(src.path), 5.0, 20.0, 1.0, ["seed"])
    params = vw.VlmParams(model=model)
    _unseeded_cache(src, params, win, summary="asked before the seed")
    return src, win, params


def test_a_description_cached_without_the_seed_is_asked_again(
    ollama, tmp_path, monkeypatch
) -> None:
    """#1871: window descriptions of an Ollama went out without the ratings' seed; those
    cached then are asked again once, with the seed."""
    ollama.replies = [REPLY]
    src, win, params = _one_window(tmp_path, monkeypatch, OLLAMA_KEY)
    sources = {str(src.path): src}
    results, stats = vw.describe_windows(vision.VisionRater(), sources, [win], params, {}, [], {})
    assert ollama.chats[0]["options"]["seed"] == vision.RATING_SEED
    assert stats["ok"] == 1 and stats["cached"] == 0
    assert results[0]["summary"] == REPLY["summary"]
    _, again = vw.describe_windows(vision.VisionRater(), sources, [win], params, {}, [], {})
    assert again["cached"] == 1 and len(ollama.chats) == 1  # asked once, then cached


def test_a_hosted_description_cached_before_is_not_asked_again(
    ollama, tmp_path, monkeypatch
) -> None:
    """A hosted request carries no seed before or after (#1866): nothing to ask again."""
    src, win, params = _one_window(tmp_path, monkeypatch, "claude@api.anthropic.com:m")
    results, stats = vw.describe_windows(
        vision.VisionRater(), {str(src.path): src}, [win], params, {}, [], {}
    )
    assert ollama.chats == [] and stats["cached"] == 1
    assert results[0]["summary"] == "asked before the seed"


def test_an_old_description_stays_while_no_vision_model_answers(
    ollama, tmp_path, monkeypatch
) -> None:
    """#1871: without a model to ask again (cached results only, a layer that stopped, a
    request that fails) the description from before the seed is still the window's result;
    it is not counted as cached, so the layer asks again when it can."""
    src, win, params = _one_window(tmp_path, monkeypatch, OLLAMA_KEY)
    sources = {str(src.path): src}
    results, stats = vw.describe_windows(None, sources, [win], params, {}, [], {})
    assert [r["summary"] for r in results] == ["asked before the seed"] and stats["cached"] == 0
    ollama.replies = ["garbage", "garbage"]
    results, stats = vw.describe_windows(vision.VisionRater(), sources, [win], params, {}, [], {})
    assert [r["summary"] for r in results] == ["asked before the seed"]
    assert stats["failed"] == 1 and stats["ok"] == 0
    stored = cache.load_json(layer_cache_path(src.cdir, "vlm", params.key()))
    assert "seed" not in stored["windows"][win.key]  # still old: asked again next time


OLD, NEW = 1_700_000_000, 1_700_000_100  # file times (s) of the older and the newer file


def said(text: str) -> list[dict[str, Any]]:
    """Parsed transcript.txt lines of game.mp4: one line, ``text``, inside the window."""
    return [{"name": "game.mp4", "source": None, "start": 6.0, "end": 8.0, "text": text}]


@pytest.mark.parametrize(
    ("stamped", "now", "transcript_newer", "reused"),
    [
        (True, "nice shot", False, True),
        (True, "what a miss", False, False),
        (False, "nice shot", False, True),
        (False, "nice shot", True, False),
        (False, "nice shot", None, True),  # no cached transcript: nothing shows a change
    ],
    ids=[
        "stamped-same",
        "stamped-changed",
        "unstamped-older-transcript",
        "unstamped-newer",
        "unstamped-untranscribed",
    ],
)
def test_a_window_described_with_an_old_transcript_is_asked_again(
    ollama, tmp_path, monkeypatch, stamped, now, transcript_newer, reused
) -> None:
    """Results made from an old transcript were reused after the transcript was made again:
    a window description asked with the transcript excerpt before was reused. One without a
    stamp (cached before descriptions recorded one) is reused while no cached transcript is
    newer than its cache file."""
    video = tmp_path / "game.mp4"
    video.write_bytes(b"footage")
    src = Source(video, 60.0, cache.source_dir(video), [])
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: list(JPEGS))
    win = vw.Window(str(video), 5.0, 20.0, 1.0, ["seed"])
    params = vw.VlmParams(model=OLLAMA_KEY)
    sources = {str(video): src}
    ollama.replies = [REPLY, REPLY]
    vw.describe_windows(vision.VisionRater(), sources, [win], params, {}, said("nice shot"), {})
    assert len(ollama.chats) == 1
    path = layer_cache_path(src.cdir, "vlm", params.key())
    if not stamped:  # as cached before descriptions recorded the stamp
        store = cache.load_json(path)
        del store["windows"][win.key]["transcript_stamp"]
        cache.save_json(path, store)
    if transcript_newer is not None:
        transcript = src.cdir / "transcript-small.json"
        cache.save_json(transcript, [{"start": 6.0, "end": 8.0, "text": now}])
        newer, older = (transcript, path) if transcript_newer else (path, transcript)
        os.utime(newer, (NEW, NEW))
        os.utime(older, (OLD, OLD))
    _, stats = vw.describe_windows(vision.VisionRater(), sources, [win], params, {}, said(now), {})
    assert len(ollama.chats) == (1 if reused else 2)
    assert (stats["cached"], stats["ok"]) == ((1, 0) if reused else (0, 1))


def test_a_window_whose_excerpt_changed_keeps_its_description_while_no_model_answers(
    ollama, tmp_path, monkeypatch
) -> None:
    """A window whose transcript excerpt changed lost its description when no model could ask
    it again; as one from before the seed (#1871) it is kept, not counted as cached, and no
    request is made."""
    video = tmp_path / "game.mp4"
    video.write_bytes(b"footage")
    src = Source(video, 60.0, cache.source_dir(video), [])
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: list(JPEGS))
    win = vw.Window(str(video), 5.0, 20.0, 1.0, ["seed"])
    params = vw.VlmParams(model=OLLAMA_KEY)
    sources = {str(video): src}
    ollama.replies = [REPLY]
    vw.describe_windows(vision.VisionRater(), sources, [win], params, {}, said("nice shot"), {})
    results, stats = vw.describe_windows(None, sources, [win], params, {}, said("a miss"), {})
    assert [r["summary"] for r in results] == [REPLY["summary"]] and len(ollama.chats) == 1
    assert (stats["cached"], stats["ok"]) == (0, 0)


class ScriptedRater:
    """A fake vision client: ``script`` maps a window number (1-based) to "ok", "fail"
    (every ask fails) or "timeout" (the ask times out)."""

    last_prompt_tokens = 1

    def __init__(self, script: dict[int, str]) -> None:
        self.script, self.asked, self.timed_out, self.cur = script, [], False, 0

    def describe(self, prompt: str, images: Any, schema: Any, **kw: Any) -> Any:
        self.timed_out = False
        self.asked.append(self.cur)
        what = self.script.get(self.cur, "ok")
        if what == "timeout":
            self.timed_out = True
            return None
        return None if what == "fail" else REPLY


def _many(
    tmp_path: Path,
    monkeypatch,
    rater: ScriptedRater,
    count: int = 10,
    windows=None,
    force=False,
    fails=0,
    timeouts=0,
):
    """Describe ``count`` windows; the rater learns the window number from build_messages."""
    src = _source(tmp_path)
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: list(JPEGS))
    wins = windows or [
        vw.Window(str(src.path), i * 30.0, i * 30.0 + 15, 1.0, ["s"]) for i in range(count)
    ]
    real = vw.build_messages

    def build(src_, win, *a, **k):
        rater.cur = int(win.start // 30) + 1
        return real(src_, win, *a, **k)

    monkeypatch.setattr(vw, "build_messages", build)
    params = vw.VlmParams(model="qwen3.5:9b")
    out = vw.describe_windows(
        rater, {str(src.path): src}, wins, params, {}, [], {}, force, fails=fails, timeouts=timeouts
    )
    return wins, out


def test_one_timeout_skips_the_window_and_the_layer_goes_on(tmp_path, monkeypatch) -> None:
    rater = ScriptedRater({3: "timeout"})
    _, (results, stats) = _many(tmp_path, monkeypatch, rater)
    assert rater.asked == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # window 3 not asked again
    assert len(results) == 9 and stats["failed"] == 1 and "stopped" not in stats
    assert stats["timeout_streak"] == 0


def test_two_timeouts_in_a_row_stop_the_layer_and_the_next_run_asks_the_rest(
    tmp_path, monkeypatch
) -> None:
    rater = ScriptedRater({3: "timeout", 4: "timeout"})
    wins, (results, stats) = _many(tmp_path, monkeypatch, rater)
    assert rater.asked == [1, 2, 3, 4]  # no retry of a window, none after the second timeout
    assert len(results) == 2 and stats["ok"] == 2 and stats["failed"] == 2
    assert stats["stopped"] == "2 windows timed out with no answered window between them"
    again = ScriptedRater({})
    _, (results, stats) = _many(tmp_path, monkeypatch, again, windows=wins)
    assert again.asked == [3, 4, 5, 6, 7, 8, 9, 10] and len(results) == 10
    assert stats["cached"] == 2 and "stopped" not in stats


def test_a_failure_between_two_timeouts_does_not_reset_the_timeout_streak(
    tmp_path, monkeypatch
) -> None:
    rater = ScriptedRater({2: "timeout", 3: "fail", 4: "timeout"})
    _, (results, stats) = _many(tmp_path, monkeypatch, rater)
    assert rater.asked == [1, 2, 3, 3, 4]
    assert (
        len(results) == 1
        and stats["stopped"] == "2 windows timed out with no answered window between them"
    )


def test_a_reply_resets_the_timeout_streak(tmp_path, monkeypatch) -> None:
    rater = ScriptedRater({2: "timeout", 4: "timeout", 6: "timeout"})
    _, (results, stats) = _many(tmp_path, monkeypatch, rater)
    assert len(results) == 7 and "stopped" not in stats


def test_timeouts_of_the_batch_before_count_toward_the_stop(tmp_path, monkeypatch) -> None:
    rater = ScriptedRater({1: "timeout"})
    _, (results, stats) = _many(tmp_path, monkeypatch, rater, timeouts=1)
    assert rater.asked == [1] and not results and "timed out" in stats["stopped"]


def test_force_stops_asking_but_keeps_the_cache_after_a_stop(tmp_path, monkeypatch) -> None:
    wins, _ = _many(tmp_path, monkeypatch, ScriptedRater({}))  # all 10 cached
    rater = ScriptedRater({1: "timeout", 2: "timeout"})
    _, (results, stats) = _many(tmp_path, monkeypatch, rater, windows=wins, force=True)
    # windows 1 and 2 time out, windows 3-10 come from the cache
    assert rater.asked == [1, 2]
    assert len(results) == 8 and stats["cached"] == 8 and "timed out" in stats["stopped"]


def test_failures_in_a_row_stop_the_layer(tmp_path, monkeypatch) -> None:
    rater = ScriptedRater(dict.fromkeys(range(2, 11), "fail"))
    _, (results, stats) = _many(tmp_path, monkeypatch, rater)
    # window 1 ok, then 3 windows (2 asks each) fail in a row
    assert rater.asked == [1, 2, 2, 3, 3, 4, 4]
    assert len(results) == 1 and stats["failed"] == 3 and "in a row" in stats["stopped"]
    assert stats["streak"] == 3


def test_failures_of_the_batch_before_count_toward_the_stop(tmp_path, monkeypatch) -> None:
    rater = ScriptedRater({1: "fail"})
    _, (results, stats) = _many(tmp_path, monkeypatch, rater, fails=2)
    assert rater.asked == [1, 1]
    assert not results and "in a row" in stats["stopped"]


def test_a_failure_followed_by_success_goes_on(tmp_path, monkeypatch) -> None:
    rater = ScriptedRater({2: "fail", 4: "fail", 5: "fail"})
    _, (results, stats) = _many(tmp_path, monkeypatch, rater)
    assert len(results) == 7 and stats["failed"] == 3 and "stopped" not in stats


def test_run_events_warns_when_the_layer_stops(extra_ok, ollama, tmp_path, monkeypatch) -> None:
    ollama.replies = [requests.Timeout("slow")] * 2  # one ask each, no retry
    with jsonout.run("events") as res:
        _run_vlm(tmp_path, monkeypatch, moments=3)
    assert len(ollama.chats) == 2
    (warning,) = res.warnings
    assert warning["code"] == "vlm_unavailable"
    assert "timed out" in warning["message"] and "3 window(s) not described" in warning["message"]


def test_vision_frames_are_capped_to_the_image_token_budget(ollama, tmp_path, monkeypatch) -> None:
    # 640 tokens of 32x32 px at 16:9: 606 px high, so 16 frames fit the 16k context
    assert vw.FRAME_HEIGHT == 606
    heights: list[int] = []
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: heights.append(a[4]) or list(JPEGS))
    src = _source(tmp_path)
    win = vw.Window(str(src.path), 5.0, 20.0, 1.0, ["seed"])
    ollama.replies = [REPLY]
    vw.describe_windows(
        vision.VisionRater(), {str(src.path): src}, [win], vw.VlmParams(), {}, [], {}
    )
    assert heights == [606]


# --------------------------------------------------------------------------- pipeline wiring


@pytest.fixture
def extra_ok(home, monkeypatch):
    """The events extra counts as installed; no model files anywhere."""
    monkeypatch.setattr(pipeline.importlib.util, "find_spec", lambda name: object())


def test_preflight_needs_no_model_files_for_the_vlm_layer(extra_ok) -> None:
    pipeline.preflight(("vlm",))
    pipeline.preflight(("ocr", "vlm"))
    # The same empty home stops a layer that has model files, and names only its files.
    with pytest.raises(FileNotFoundError, match=r"cutpoint setup --only panns$"):
        pipeline.preflight(("audio", "vlm"))


def _run_vlm(
    tmp_path: Path,
    monkeypatch,
    hl_settings: dict[str, Any] | None = None,
    moments: int = 1,
    **kw: Any,
) -> dict[str, Any]:
    """``run_events`` with the VLM layer only over one fake source (``kw``: more of its
    arguments; ``hl_settings``: the analysis's ``settings``); returns events.json."""
    src = _source(tmp_path)
    project = tmp_path / "proj"
    project.mkdir(exist_ok=True)
    cands = [
        {"id": f"h{i + 1:03d}", "source": str(src.path), "start": 10.0 + 20 * i,
         "end": 14.0 + 20 * i, "score": 70}
        for i in range(moments)
    ]  # fmt: skip
    extra = {"settings": hl_settings} if hl_settings is not None else {}
    stub_run_events(monkeypatch, [src], {"candidates": cands, **extra})
    monkeypatch.setattr(pipeline, "detect_ocr_events", lambda *a, **k: ([], {}))
    monkeypatch.setattr(vw, "grab_frames", lambda *a, **k: list(JPEGS))
    jpath, _ = pipeline.run_events(project, layers=("vlm",), **kw)
    return cache.load_json(jpath)


def test_run_events_describes_windows_with_the_vision_client(
    extra_ok, ollama, tmp_path, monkeypatch
) -> None:
    ollama.replies = [REPLY]
    data = _run_vlm(tmp_path, monkeypatch)
    assert len(ollama.chats) == 1 and ollama.unloads == [{"model": "qwen3.5:9b", "keep_alive": 0}]
    assert data["settings"]["vlm"]["model"] == "ollama@127.0.0.1:11434:qwen3.5:9b"
    assert "audio" not in data["settings"]["vlm"]
    vlm = [e for e in data["events"] if e["kind"] == "vlm"]
    assert [e["label"] for e in vlm] == ["player gets a kill"]
    assert data["stats"]["vlm"]["ok"] == 1


def test_run_events_without_the_vision_model_keeps_going(
    extra_ok, home, tmp_path, monkeypatch, caplog
) -> None:
    def down(*_a, **_k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(vision.requests, "get", down)
    monkeypatch.setattr(vision.requests, "post", down)
    with caplog.at_level(logging.WARNING), jsonout.run("events") as res:
        data = _run_vlm(tmp_path, monkeypatch)
    assert not [e for e in data["events"] if e["kind"] == "vlm"]
    assert any("not available" in r.getMessage() for r in caplog.records)
    # --json callers see that the layer was skipped
    (warning,) = res.warnings
    assert warning["code"] == "vlm_unavailable" and "not available" in warning["message"]


def _unseed_cached_windows(tmp_path: Path) -> None:
    """Make every cached window description one from before #1871 (no ``seed``)."""
    (path,) = (tmp_path / "cache").glob("events-vlm-*.json")
    doc = cache.load_json(path)
    for rec in doc["windows"].values():
        del rec["seed"]
    cache.save_json(path, doc)


def test_run_events_asks_again_for_a_description_cached_without_the_seed(
    extra_ok, ollama, tmp_path, monkeypatch
) -> None:
    """#1871: a description from before the seed is asked again once, then cached."""
    ollama.replies = [REPLY]
    _run_vlm(tmp_path, monkeypatch)
    _unseed_cached_windows(tmp_path)
    ollama.replies = [REPLY | {"summary": "again"}]
    data = _run_vlm(tmp_path, monkeypatch)
    assert len(ollama.chats) == 2 and ollama.chats[1]["options"]["seed"] == vision.RATING_SEED
    assert data["stats"]["vlm"]["ok"] == 1
    _run_vlm(tmp_path, monkeypatch)
    assert len(ollama.chats) == 2  # the new description is cached


def test_run_events_without_the_vision_model_keeps_a_description_cached_without_the_seed(
    extra_ok, ollama, tmp_path, monkeypatch
) -> None:
    """#1871: with no vision model reachable a description from before the seed is not lost
    from the events (nor the layer, nor the window): it stays until the model can ask again."""
    ollama.replies = [REPLY]
    _run_vlm(tmp_path, monkeypatch)
    _unseed_cached_windows(tmp_path)

    def down(*_a, **_k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(vision.requests, "get", down)
    monkeypatch.setattr(vision.requests, "post", down)
    with jsonout.run("events") as res:
        data = _run_vlm(tmp_path, monkeypatch)
    vlm = [e for e in data["events"] if e["kind"] == "vlm"]
    assert [e["label"] for e in vlm] == ["player gets a kill"]
    assert [w["code"] for w in res.warnings] == ["vlm_unavailable"]
    assert "vlm" in data["settings"]["layers_ran"]


@pytest.mark.parametrize("force", [(), ("vlm",)], ids=["cached", "force-vlm"])
def test_run_events_without_the_vision_model_keeps_cached_descriptions(
    extra_ok, ollama, tmp_path, monkeypatch, force
) -> None:
    ollama.replies = [REPLY]
    _run_vlm(tmp_path, monkeypatch)  # describes the window and caches it
    ollama.replies = [REPLY]  # a second window for the forced run, if it were asked

    def down(*_a, **_k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(vision.requests, "get", down)
    monkeypatch.setattr(vision.requests, "post", down)
    with jsonout.run("events") as res:
        data = _run_vlm(tmp_path, monkeypatch, force=force)
    # --force vlm with the model down keeps the saved description instead of losing it
    vlm = [e for e in data["events"] if e["kind"] == "vlm"]
    assert [e["label"] for e in vlm] == ["player gets a kill"]
    assert data["stats"]["vlm"]["cached"] == 1
    assert not {"streak", "timeout_streak"} & data["stats"]["vlm"].keys()
    assert [w["code"] for w in res.warnings] == (["vlm_unavailable"] if force else [])


def test_run_events_passes_the_ollama_options_to_the_vision_client(
    extra_ok, home, tmp_path, monkeypatch
) -> None:
    seen: list[tuple[Any, ...]] = []
    real = pipeline.VisionRater

    def rater(*a: Any, **k: Any) -> vision.VisionRater:
        seen.append((a, k))
        return real(*a, **k)

    monkeypatch.setattr(pipeline, "VisionRater", rater)
    monkeypatch.setattr(vision.VisionRater, "available", lambda self: False)
    data = _run_vlm(
        tmp_path, monkeypatch, ollama_url="http://gpu-box:11434", ollama_model="my-vl:7b"
    )
    assert seen == [(("http://gpu-box:11434", "my-vl:7b"), {})]
    assert data["settings"]["vlm"]["model"] == "ollama@gpu-box:11434:my-vl:7b"


# --------------------------------------------------------------------------- --context (#1068)
def test_run_events_without_context_sends_none_and_records_none(
    extra_ok, ollama, tmp_path, monkeypatch
) -> None:
    ollama.replies = [REPLY]
    data = _run_vlm(tmp_path, monkeypatch, hl_settings={"style": "gaming"})
    assert "<description>" not in json.dumps(ollama.chats)
    assert "context" not in data["settings"]["vlm"]


@pytest.mark.parametrize(
    ("hl_settings", "context", "sent"),
    [
        ({"context": "recorded words"}, None, "recorded words"),  # the analysis's own
        ({"context": "recorded words"}, "explicit words", "explicit words"),  # the call wins
    ],
)
def test_run_events_puts_the_context_in_the_window_prompts(
    extra_ok, ollama, tmp_path, monkeypatch, hl_settings, context, sent
) -> None:
    ollama.replies = [REPLY]
    data = _run_vlm(tmp_path, monkeypatch, hl_settings=hl_settings, context=context)
    sent_text = json.dumps(ollama.chats)
    assert sent in sent_text and sent_text.count("<description>") == 1
    other = "recorded words" if sent == "explicit words" else "explicit words"
    assert other not in sent_text
    assert data["settings"]["vlm"]["context"] == sent


def test_a_changed_context_describes_the_windows_again(
    extra_ok, ollama, tmp_path, monkeypatch
) -> None:
    ollama.replies = [REPLY]
    _run_vlm(tmp_path, monkeypatch)
    ollama.replies = [REPLY]
    data = _run_vlm(tmp_path, monkeypatch, context="chest mount")  # not the cached description
    assert len(ollama.chats) == 2 and data["stats"]["vlm"].get("cached", 0) == 0
    ollama.replies = [REPLY]
    data = _run_vlm(tmp_path, monkeypatch, context="chest mount")
    assert len(ollama.chats) == 2 and data["stats"]["vlm"]["cached"] == 1
