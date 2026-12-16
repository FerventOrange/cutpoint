"""VL framing check (detection / QA only): reply parsing and retry, frame sampling and
the per-view reply cache.

The vision model is mocked; no network.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests

from cutpoint import activity, ffmpeg_utils, memguard
from cutpoint.pano import vlcheck as V
from cutpoint.pano import x3


@pytest.mark.parametrize(
    ("content", "thinking", "want"),
    [
        (
            '{"blocked": true, "where": "Right", "what": "arm", "low_info": false}',
            "",
            {"blocked": True, "where": "right", "what": "arm", "low_info": False},
        ),
        # wrapped as {"frames": [...]}, string booleans, British spelling
        (
            'ok {"frames": [{"blocked": "true", "where": "centre", "what": "mitten"}]}',
            "",
            {"blocked": True, "where": "center", "what": "mitten", "low_info": False},
        ),
        # blocked without a usable where -> center
        ('{"blocked": true, "where": "everywhere"}', "", {"where": "center"}),
        # reply cut off: the last answer drafted in the reasoning
        (
            "",
            'maybe {"blocked": true, "where": "left"} no: {"blocked": false, "low_info": true}',
            {"blocked": False, "low_info": True},
        ),
        ('{"score": 3}', "", None),
    ],
)
def test_parse_reply(content: str, thinking: str, want: dict[str, Any] | None) -> None:
    got = V.parse_reply(content, thinking)
    if want is None:
        assert got is None
    else:
        assert got is not None and want.items() <= got.items()


def test_unparseable_reply_is_retried_once_with_the_short_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chk = V.VLChecker(url="http://127.0.0.1:1", model="m")
    prompts: list[str] = []
    replies = iter([{"content": ""}, {"content": '{"blocked": true, "where": "left"}'}])
    monkeypatch.setattr(
        chk, "_post", lambda prompt, image, n: prompts.append(prompt) or next(replies)
    )
    assert chk.ask(b"jpeg")["where"] == "left"
    assert prompts == list(V.prompts_for(activity.default_prompts()))
    monkeypatch.setattr(chk, "_post", lambda prompt, image, n: {"content": "?"})
    assert chk.ask(b"jpeg") is None


def test_a_server_that_stops_answering_is_not_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    chk = V.VLChecker(url="http://127.0.0.1:1", model="m")
    posts: list[str] = []

    def down(url: str, **kw: Any) -> None:
        posts.append(url)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "post", down)
    assert chk.ask(b"jpeg") is None and chk.dead
    assert chk.ask(b"jpeg") is None and len(posts) == 1


def test_unload_frees_the_model_only_after_a_check(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    chk = V.VLChecker(url="http://127.0.0.1:1", model="m")
    posts: list[tuple[str, dict]] = []

    class Resp:
        is_redirect = False

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {"message": {"content": '{"blocked": false}'}}

    monkeypatch.setattr(
        requests, "post", lambda url, json, **kw: posts.append((url, json)) or Resp()
    )
    with caplog.at_level(logging.INFO, logger="cutpoint.vision"):
        chk.unload()
    assert posts == []  # nothing asked yet: nothing to unload
    assert any("left as it was (no request this run)" in m for m in caplog.messages)
    chk.ask(b"jpeg")
    chk.unload()
    assert posts[-1] == ("http://127.0.0.1:1/api/generate", {"model": "m", "keep_alive": 0})


@pytest.mark.parametrize("preloaded", [True, False], ids=["loaded-before", "loaded-by-run"])
def test_unload_frees_only_a_model_this_run_loaded(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, preloaded: bool
) -> None:
    """#888: a model the AI Chat or another job had loaded stays loaded; a line either way."""
    chk = V.VLChecker(url="http://127.0.0.1:1", model="m")
    monkeypatch.setattr(memguard, "ollama_loaded", lambda u, m, num_ctx=None: preloaded)
    monkeypatch.setattr(memguard, "check_vision", lambda rater: None)
    posts: list[str] = []

    def post(url: str, json: dict, **kw: Any) -> Any:
        posts.append(url)
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b'{"message": {"content": "{\\"blocked\\": false}"}}'
        return resp

    monkeypatch.setattr(requests, "post", post)
    chk.ask(b"jpeg")
    with caplog.at_level(logging.INFO, logger="cutpoint.vision"):
        chk.unload()
    unloaded = posts[-1].endswith("/api/generate")
    assert unloaded is not preloaded
    want = "left loaded (not loaded by this run)" if preloaded else "Unloaded vision model m"
    assert any(want in m for m in caplog.messages)


def test_a_model_the_memory_guard_freed_counts_as_loaded_by_this_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#888 F2: loaded before the run, freed by the memory guard, reloaded by this run."""
    chk = V.VLChecker(url="http://127.0.0.1:1", model="m")
    loaded = [True]
    monkeypatch.setattr(memguard, "ollama_loaded", lambda u, m, num_ctx=None: loaded[0])
    monkeypatch.setattr(memguard, "check_vision", lambda rater: loaded.__setitem__(0, False))
    resp = requests.Response()
    resp.status_code, resp._content = 200, b"{}"
    monkeypatch.setattr(requests, "post", lambda url, **kw: resp)
    chk._post("p", b"img", 10)
    assert chk.preloaded is False


def test_a_local_vision_server_gets_the_memory_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """#887: a llama-server on this machine as the Vision provider: the RAM floor first."""
    chk = V.VLChecker(url="http://127.0.0.1:1", model="m")

    order: list[str] = []

    class Via:
        def ask(self, prompt: str, jpegs: list[bytes]) -> str:
            order.append("ask")
            return '{"blocked": false}'

    chk.rater.via = Via()
    chk.rater.url, chk.rater.provider_name = "http://127.0.0.1:8080/v1", "llama-server"
    monkeypatch.setattr(memguard, "check_vision", lambda rater: order.append(rater.url))
    assert chk.ask(b"jpeg") is not None
    assert order == ["http://127.0.0.1:8080/v1", "ask"]


def path_of(suspect: list[float]) -> dict[str, Any]:
    keys = [{"t": t / 2, "yaw": 30.0, "pitch": -8.0, "fov": 86.0} for t in range(25)]
    return {
        "clip": "c1",
        "segment": {"start": 1.0, "end": 10.0},
        "keys": keys,
        "vl_suspect": suspect,
    }


def test_sample_times_sparse_baseline_plus_thinned_suspects() -> None:
    # 9 s: baseline 1.5 / 4.5 / 7.5 s; suspects 3.0 then 8.5 (2.0 too close, 3.4 thinned);
    # no gap of 4.5 s is left for a midpoint
    got = V.sample_times(path_of([3.0, 4.0, 4.4, 9.5]), every=3.0, max_frames=8)
    assert got.tolist() == pytest.approx([1.5, 3.0, 4.5, 7.5, 8.5])
    assert V.sample_times(path_of([])).tolist() == pytest.approx([1.5, 4.5, 7.5])
    # 20 s, 4 frames, 2 suspects: baseline 5 / 15 s, then both suspects; no hole of dur/2
    long = path_of([9.0, 19.0])
    long["segment"]["end"] = 21.0
    got = V.sample_times(long, every=3.0, max_frames=4)
    assert got.tolist() == pytest.approx([5.0, 8.0, 15.0, 18.0])
    assert np.diff([0.0, *got, 20.0]).max() < 20.0 / 2


def test_check_preview_reports_bad_frames_and_reuses_cached_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ffmpeg_utils, "grab_images", lambda video, t, **kw: [f"{t:.1f}".encode()])

    class Fake:
        model = "fake-vl"
        provider_name = wording = host = ""
        calls = 0

        def ask(self, jpeg: bytes) -> dict[str, Any] | None:
            self.calls += 1
            if jpeg == b"4.5":
                return None  # unanswered: skipped, not cached
            bad = jpeg == b"1.5"
            return {
                "blocked": bad,
                "where": "left" if bad else "none",
                "what": "arm",
                "low_info": False,
            }

    fake = Fake()
    preview = tmp_path / "p.mp4"
    flags, rec = V.check_preview(fake, preview, path_of([]))  # type: ignore[arg-type]
    assert [f.t for f in flags] == [2.5, 8.5] and flags[0].blocked
    assert (rec["frames"], rec["bad"], rec["cached"]) == (2, 1, 0)
    assert rec["flags"][0]["where"] == "left"
    V._MEMO.clear()  # from the disk cache now; only the unanswered frame is asked again
    _, rec = V.check_preview(fake, preview, path_of([]))  # type: ignore[arg-type]
    assert (fake.calls, rec["cached"]) == (4, 2)


def test_a_save_keeps_the_verdicts_another_run_saved_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, home
) -> None:
    """#1734: two 360 analyses of one clip at once; the last save dropped the other's."""
    monkeypatch.setattr(ffmpeg_utils, "grab_images", lambda video, t, **kw: [b"x"])
    path = path_of([])
    file = V._cache_file(str(path.get("clip", "clip")), str(path.get("source", "")))
    verdict = {"blocked": False, "where": "none", "what": "", "low_info": False}
    theirs = V.frame_key(path, 2.5, "other-vl")

    class Fake:
        model = "fake-vl"
        provider_name = wording = host = ""

        def ask(self, jpeg: bytes) -> dict[str, Any] | None:
            # the other run saves after this one loaded the file
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps({theirs: verdict}))
            return verdict

    V._MEMO.clear()
    _, rec = V.check_preview(Fake(), tmp_path / "p.mp4", path)  # type: ignore[arg-type]
    saved = json.loads(file.read_text())
    assert theirs in saved and len(saved) == rec["frames"] + 1


def test_verdicts_of_another_prompt_version_are_not_read_and_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, home
) -> None:
    monkeypatch.setattr(ffmpeg_utils, "grab_images", lambda video, t, **kw: [b"x"])

    class Fake:
        model = "fake-vl"
        provider_name = wording = host = ""
        calls = 0

        def ask(self, jpeg: bytes) -> dict[str, Any] | None:
            self.calls += 1
            return {"blocked": False, "where": "none", "what": "", "low_info": False}

    fake, path = Fake(), path_of([])
    file = V._cache_file(str(path.get("clip", "clip")), str(path.get("source", "")))
    old = V.frame_key(path, 2.5, "fake-vl").replace(f"{V.VL_VERSION}|", f"{V.VL_VERSION - 1}|", 1)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        json.dumps({old: {"blocked": True, "where": "left", "what": "", "low_info": False}})
    )
    V._MEMO.clear()
    flags, rec = V.check_preview(fake, tmp_path / "p.mp4", path)  # type: ignore[arg-type]
    assert rec["cached"] == 0 and fake.calls == rec["frames"] and not flags[0].blocked
    assert old not in json.loads(file.read_text())
    file.write_text("[1]")  # an older file of another shape does not crash
    V._MEMO.clear()
    V.check_preview(fake, tmp_path / "p.mp4", path)  # type: ignore[arg-type]


def test_a_redirect_is_not_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    """#719: a 307 is an Ollama HTTP error like any other: one request, not followed, and
    the server counts as dead."""
    chk = V.VLChecker(url="http://127.0.0.1:1", model="m")
    sent: list[tuple[str, bool]] = []

    def moved(url: str, json: dict, timeout: Any, allow_redirects: bool = True, **_k: Any) -> Any:
        sent.append((url, allow_redirects))
        resp = requests.Response()
        resp.status_code = 307
        resp.headers["Location"] = "http://elsewhere.example.com/api/chat"
        return resp

    monkeypatch.setattr(requests, "post", moved)
    assert chk.ask(b"jpeg") is None and chk.dead
    assert sent == [("http://127.0.0.1:1/api/chat", False)]


def _ctx_sent(monkeypatch: pytest.MonkeyPatch, url: str, loaded: int | None) -> tuple[Any, list]:
    """A checker for ``url`` whose Ollama has the model loaded with ``loaded``: the
    ``num_ctx`` it sends and the contexts the memory guard is given."""
    chk = V.VLChecker(url=url, model="m")
    chk.rater._consent_needed = None
    probed: list[tuple[str, str]] = []
    guarded: list[int | None] = []
    monkeypatch.setattr(memguard, "ollama_context", lambda u, m: probed.append((u, m)) or loaded)
    monkeypatch.setattr(memguard, "check_vision", lambda rater: guarded.append(rater.num_ctx))
    monkeypatch.setattr(memguard, "ollama_loaded", lambda u, m, num_ctx=None: False)
    sent: list[int] = []

    def post(url: str, json: dict, timeout: Any, allow_redirects: bool = True, **_k: Any) -> Any:
        sent.append(json["options"]["num_ctx"])
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b'{"message": {"content": "{}"}}'
        return resp

    monkeypatch.setattr(requests, "post", post)
    chk._post("p", b"img", 10)
    return sent, [probed, guarded]


def test_a_larger_loaded_context_is_reused_and_seen_by_the_memory_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#865: no reload of a model the AI Chat loaded with 50000."""
    sent, (probed, guarded) = _ctx_sent(monkeypatch, "http://127.0.0.1:11434", 50000)
    assert sent == [50000] and guarded == [50000] and probed


def test_nothing_loaded_gets_8192(monkeypatch: pytest.MonkeyPatch) -> None:
    sent, (_, guarded) = _ctx_sent(monkeypatch, "http://127.0.0.1:11434", None)
    assert sent == [8192] and guarded == [8192]


def test_a_remote_ollama_is_not_asked_for_its_context(monkeypatch: pytest.MonkeyPatch) -> None:
    sent, (probed, guarded) = _ctx_sent(monkeypatch, "http://gpu-box.example.com:11434", 50000)
    assert sent == [8192] and guarded == [8192] and not probed


def test_the_verdict_file_is_named_by_recording_and_clip(home) -> None:
    """A658/A659: a path file's ``clip`` is no path part, and clip 029 of two recordings
    keeps two verdict files."""
    folder = V._cache_file("029").parent
    escaped = V._cache_file("../../x", "a.insv")
    assert escaped.parent == folder and ".." not in escaped.name
    assert V._cache_file("029", "a.insv") != V._cache_file("029", "b.insv")


def test_two_recordings_with_one_clip_number_keep_apart_verdicts(home) -> None:
    """A207: the clip ids and the sources of two recordings numbered 029 differ."""
    old = V._cache_file(x3.clip_key("20240831", "194807", "029"), "LRV_20240831_194807_01_029.lrv")
    new = V._cache_file(x3.clip_key("20260122", "132929", "029"), "LRV_20260122_132929_11_029.lrv")
    assert old != new


def test_the_check_goes_through_the_vision_rater_s_free_text_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A368: one ``VisionRater.ask_text`` turn per frame: the JPEG, no ``format``, no
    thinking, the check's context and token budget; "loaded before" is asked once."""
    chk = V.VLChecker(url="http://127.0.0.1:1", model="m")
    probes: list[str] = []
    monkeypatch.setattr(
        memguard, "ollama_loaded", lambda u, m, num_ctx=None: probes.append(m) or False
    )
    monkeypatch.setattr(memguard, "check_vision", lambda rater: None)
    monkeypatch.setattr(memguard, "ollama_context", lambda u, m: None)
    sent: list[dict] = []

    def post(url: str, json: dict, **kw: Any) -> Any:
        sent.append(json)
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b'{"message": {"content": "", "thinking": "{\\"low_info\\": true}"}}'
        return resp

    monkeypatch.setattr(requests, "post", post)
    assert chk.ask(b"jpeg")["low_info"] is True  # the verdict found in the thinking
    assert chk.ask(b"jpeg")["low_info"] is True
    [first, *_] = sent
    assert "format" not in first and first["think"] is False
    assert first["messages"][0]["images"] == ["anBlZw=="]  # b"jpeg"
    assert first["options"]["num_ctx"] == V.CHECK_NUM_CTX
    assert first["options"]["num_predict"] == V.NUM_PREDICT[0]
    assert len(probes) == 1 and chk.preloaded is False


def test_a_newer_version_key_survives_a_save(tmp_path: Path, monkeypatch, home) -> None:
    monkeypatch.setattr(ffmpeg_utils, "grab_images", lambda video, t, **kw: [b"x"])

    class Fake:
        model = "fake-vl"
        provider_name = wording = host = ""

        def ask(self, jpeg: bytes) -> dict[str, Any] | None:
            return {"blocked": False, "where": "none", "what": "", "low_info": False}

    path = path_of([])
    file = V._cache_file(str(path.get("clip", "clip")), str(path.get("source", "")))
    newer = f"{V.VL_VERSION + 1}|other-model|h|1.00|0|0|90"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({newer: {"blocked": False}}))
    assert V.has_current_entries({newer: {}})
    assert not V.has_current_entries({"junk": {}, f"{V.VL_VERSION - 1}|m": {}})
    V._MEMO.clear()
    V.check_preview(Fake(), tmp_path / "p.mp4", path)  # type: ignore[arg-type]
    assert newer in json.loads(file.read_text())
