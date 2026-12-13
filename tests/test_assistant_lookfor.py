"""AI Chat's ``look_for`` (CLIP search of the whole timeline, #529) and the ``color`` op.

No test loads CLIP or reads a real cache: the cached visual layer and the text embedding are
stubbed with small vectors (cosine 0 for most frames, 0.3 for a run of them).
"""

from __future__ import annotations

import importlib.util as util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant_helpers import CANDS, SEQ, A, B, FakeProvider, call, durations, project, run
from cutpoint import ui
from cutpoint.assistant import context, lookfor, ops, prompting, session
from cutpoint.assistant import store as ai_store
from cutpoint.assistant.providers import Capabilities, Reply
from cutpoint.events import visual as V
from cutpoint.moments import moments_view

TEXT = np.eye(768, dtype=np.float32)[0]


def frames(
    n: int, hot: range | list[int], cos: float = 0.3, meta: dict[str, Any] | None = None
) -> SimpleNamespace:
    """``n`` frames at 1 fps whose cosine with :data:`TEXT` is 0, and ``cos`` for ``hot``;
    ``meta`` is the cache meta (default: made with the calibrated CLIP model)."""
    rng = np.random.default_rng(n)
    emb = rng.normal(size=(n, 768)).astype(np.float32)
    emb[:, 0] = 0
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    for i in hot:
        emb[i] = cos * TEXT + np.sqrt(1 - cos**2) * emb[i]
    if meta is None:
        meta = {"params": {"layer": "visual", "clip": list(lookfor.CALIBRATED_FOR)}}
    return SimpleNamespace(t=np.arange(n, dtype=np.float32), mean_emb=emb, meta=meta)


@pytest.fixture
def clip(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """CLIP present. A: a clear run (cosine 0.3) at 12-16 s that a moment covers, a strong but
    not clear one (0.23) at 50-54 s, a weak one (0.21) at 70-74 s and one under the floor
    (0.19) at 85-89 s. B: a clear run at 10-14 s that nothing covers. The dict records the
    text queries."""
    layers = {A: frames(100, range(12, 17)), B: frames(30, range(10, 15))}
    for lo, cos in ((50, 0.23), (70, 0.21), (85, 0.19)):
        layers[A].mean_emb[lo : lo + 5] = (
            cos * TEXT + np.sqrt(1 - cos**2) * layers[A].mean_emb[lo : lo + 5]
        )
    asked: dict[str, Any] = {"queries": [], "loads": []}

    def load_visual(src: Path, params: Any = None) -> Any:
        asked["loads"].append(Path(src).as_posix())
        return layers.get(Path(src).as_posix())

    def text_embeddings(prompts: tuple[str, ...], models: Any = None, *, save: bool = True):
        asked["queries"].append((prompts, save))
        return TEXT[None]

    monkeypatch.setattr(lookfor, "unavailable", lambda: None)
    monkeypatch.setattr(V, "load_visual", load_visual)
    monkeypatch.setattr(V, "text_embeddings", text_embeddings)
    return asked


COVER = [{"id": "c9", "source": A, "start": 11.0, "end": 18.0}]


def search(query: str = "powder spray", limit: int = 5, cover=COVER) -> lookfor.Found:
    return lookfor.Finder([A, B, "/v/none.mp4"]).search(
        query, limit, cover, {A: 100.0, B: 30.0, "/v/none.mp4": 50.0}
    )


def test_the_whole_timeline_is_scored_not_only_the_candidates(clip) -> None:
    found = search()
    assert (found.searched, found.total) == (2, 3)
    # The run a moment covers is that moment's match; the clear uncovered one is new; the
    # uncovered ones below the clear bar are listed too (strong at 0.23, weak at 0.21), the
    # run under the floor (0.19) is not.
    got = {(h.source, round(h.start), cover) for h, cover in found.hits}
    assert got == {(A, 12, "c9"), (B, 10, None), (A, 50, None), (A, 70, None)}
    by = {(h.source, round(h.start)): h for h, _ in found.hits}
    assert (by[B, 10].start, by[B, 10].end) == (10.0, 15.0)
    assert [by[k].confidence for k in ((A, 12), (B, 10), (A, 50), (A, 70))] == [
        "strong",
        "strong",
        "strong",
        "weak",
    ]
    assert [by[k].clear for k in ((A, 12), (B, 10), (A, 50), (A, 70))] == [True, True, False, False]
    assert by[B, 10].match == by[A, 12].match == 10  # (0.3 - 0.19) / 0.11 x 10
    assert found.best == 10
    # best first
    assert [h.cos for h, _ in found.hits] == sorted((h.cos for h, _ in found.hits), reverse=True)
    # a free-text query never writes a text-<hash>.npy under models/clip
    assert clip["queries"] == [(("powder spray",), False)]


def test_a_weak_match_is_listed_with_its_label_and_a_covered_one_keeps_its_moment(clip) -> None:
    weak = [{"id": "w1", "source": A, "start": 69.0, "end": 76.0}]
    got = {(h.confidence, cover) for h, cover in search(cover=[*COVER, *weak]).hits}
    assert ("weak", "w1") in got and ("strong", "c9") in got


def test_a_query_the_footage_cannot_answer_lists_nothing_or_only_a_few_weak(
    clip, monkeypatch
) -> None:
    monkeypatch.setattr(V, "load_visual", lambda *_a, **_k: frames(30, []))  # cosine 0
    found = search()
    assert found.hits == [] and found.best == 0
    # sources at the floor's edge: at most MAX_UNSURE weak rows, never a new moment
    noisy = frames(120, [])
    for lo in range(0, 120, 25):
        noisy.mean_emb[lo : lo + 3] = (
            0.205 * TEXT + np.sqrt(1 - 0.205**2) * noisy.mean_emb[lo : lo + 3]
        )
    monkeypatch.setattr(V, "load_visual", lambda *_a, **_k: noisy)
    found = search(cover=[])
    assert 0 < len(found.hits) <= lookfor.MAX_UNSURE
    assert all(h.confidence == "weak" and not h.clear for h, _ in found.hits)


def test_hits_are_capped_by_limit_and_new_moments_by_max_new(clip, monkeypatch) -> None:
    assert len(search(limit=1).hits) == 1
    monkeypatch.setattr(lookfor, "MAX_NEW", 1)
    clear = [h for h, c in search(cover=[]).hits if c is None and h.clear]
    assert len(clear) == 1


def test_unsure_rows_are_capped(clip, monkeypatch) -> None:
    monkeypatch.setattr(lookfor, "MAX_UNSURE", 1)
    got = [h for h, _ in search().hits if h.confidence == "weak" or h.cos < lookfor.NEW_MIN]
    assert len(got) == 1 and got[0].cos == pytest.approx(0.23, abs=1e-3)


def test_the_embeddings_are_read_once_per_finder(clip) -> None:
    finder = lookfor.Finder([A, B])
    for query in ("one", "two"):
        finder.search(query, 5, [], {})
    assert clip["loads"] == [A, B]
    assert [q[0] for q in clip["queries"]] == [("one",), ("two",)]


def test_lite_names_the_edition_and_the_install_command(monkeypatch) -> None:
    monkeypatch.undo()  # the fixture is not used: the real check, with torch hidden
    real = util.find_spec
    monkeypatch.setattr(util, "find_spec", lambda m, *a: None if m == "torch" else real(m, *a))
    why = lookfor.unavailable()
    assert why is not None and "not available in Cutpoint lite" in why
    with pytest.raises(lookfor.LookForError, match="not available in Cutpoint lite") as e:
        lookfor.Finder([A]).search("x", 5, [], {})
    assert e.value.reason == lookfor.NO_LITE == "Visual search isn't in Cutpoint lite"


def test_missing_clip_weights_say_how_to_get_them(clip, monkeypatch) -> None:
    def missing(*_a: Any, **_k: Any):
        raise V.ClipWeightsMissing("CLIP weights not found in /models")

    monkeypatch.setattr(V, "text_embeddings", missing)
    with pytest.raises(lookfor.LookForError, match=r"cutpoint setup --only visual") as e:
        search()
    assert e.value.reason == lookfor.NO_WEIGHTS


def test_no_cached_embeddings_say_so(clip, monkeypatch) -> None:
    monkeypatch.setattr(V, "load_visual", lambda *_a, **_k: None)
    with pytest.raises(lookfor.LookForError, match="no source of this project has cached") as e:
        search()
    assert "--visual-index" in str(e.value)
    assert e.value.reason == lookfor.NO_INDEX  # what the page shows


def test_the_thresholds_are_calibrated_for_the_model_that_makes_the_index() -> None:
    """A1085/A304: changing the CLIP model without calibrating look_for's bars again fails here."""
    assert lookfor.CALIBRATED_FOR == (V.CLIP_ARCH, V.CLIP_PRETRAINED)
    assert V.VisualParams().key()["clip"] == list(lookfor.CALIBRATED_FOR)
    assert V.LightParams().key()["clip"] == list(lookfor.CALIBRATED_FOR)


@pytest.mark.parametrize(
    "meta",
    [
        {},  # no .json next to the cache, or a damaged one
        {"frames": 30, "mode": "keyframes"},  # no params
        {"params": {"layer": "visual"}},  # params without the model
        {"params": {"clip": "ViT-B-32"}},  # not an (arch, tag) pair
        {"params": None},
    ],
)
def test_meta_without_the_model_counts_as_this_installs_model(meta) -> None:
    """The model is part of the cache key, so a file found without it was made with it."""
    assert lookfor.clip_of(meta) == (V.CLIP_ARCH, V.CLIP_PRETRAINED)


def test_a_legacy_index_without_the_model_is_searched_as_before(clip, monkeypatch) -> None:
    before = [(h.source, h.start, h.end, round(h.cos, 4), c) for h, c in search().hits]
    layers = {A: frames(100, range(12, 17), meta={}), B: frames(30, range(10, 15), meta={})}
    for lo, cos in ((50, 0.23), (70, 0.21), (85, 0.19)):
        layers[A].mean_emb[lo : lo + 5] = (
            cos * TEXT + np.sqrt(1 - cos**2) * layers[A].mean_emb[lo : lo + 5]
        )
    monkeypatch.setattr(V, "load_visual", lambda src, *_a, **_k: layers.get(Path(src).as_posix()))
    found = search()
    assert found.searched == 2
    assert [(h.source, h.start, h.end, round(h.cos, 4), c) for h, c in found.hits] == before


def test_an_index_of_another_clip_model_is_skipped_with_a_message(clip, monkeypatch) -> None:
    other = {"params": {"layer": "visual", "clip": ["ViT-B-32", "laion2b_s34b_b79k"]}}
    monkeypatch.setattr(V, "load_visual", lambda *_a, **_k: frames(30, range(10, 15), meta=other))
    with pytest.raises(lookfor.LookForError) as e:
        search()
    msg = str(e.value)
    assert "ViT-B-32/laion2b_s34b_b79k" in msg
    assert "ViT-L-14-quickgelu/openai" in msg and "find_moments" in msg
    assert e.value.reason == lookfor.NO_MODEL
    assert clip["queries"] == []  # nothing searched: no text embedding either


def test_only_the_sources_of_another_model_are_skipped(clip, monkeypatch) -> None:
    other = {"params": {"clip": ["ViT-B-32", "openai"]}}
    good = V.load_visual

    def load(src: Path, params: Any = None):
        if Path(src).as_posix() == A:
            return frames(100, range(12, 17), meta=other)
        return good(src)

    monkeypatch.setattr(V, "load_visual", load)
    found = search()
    assert found.searched == 1 and {h.source for h, _ in found.hits} == {B}


def test_a_light_index_of_another_model_is_skipped_too(clip, monkeypatch) -> None:
    other = {"params": {"layer": "visual_light", "clip": ["ViT-B-32", "openai"]}}
    monkeypatch.setattr(V, "load_visual", lambda *_a, **_k: None)
    monkeypatch.setattr(V, "load_visual_light", lambda *_a, **_k: frames(30, [], meta=other))
    with pytest.raises(lookfor.LookForError) as e:
        search()
    assert e.value.reason == lookfor.NO_MODEL


def test_the_page_and_the_model_hear_of_another_clip_model(clip, monkeypatch) -> None:
    other = {"params": {"clip": ["ViT-B-32", "openai"]}}
    monkeypatch.setattr(V, "load_visual", lambda *_a, **_k: frames(30, [], meta=other))
    provider = FakeProvider([call("look_for", query="sunset"), Reply("ok")])
    turn = run(provider)
    ev = next(e for e in turn.events if e.get("name") == "look_for")
    assert "ViT-B-32/openai" in ev["error"] and ev["reason"] == lookfor.NO_MODEL


def test_the_tool_reply_names_sources_skipped_for_another_clip_model(clip, monkeypatch) -> None:
    """#1085 F1: a source of another model is not one without cached frames."""
    other = {"params": {"clip": ["ViT-B-32", "openai"]}}
    good = V.load_visual

    def load(src: Path, params: Any = None):
        if Path(src).as_posix() == A:
            return frames(100, range(12, 17), meta=other)
        return good(src)

    monkeypatch.setattr(V, "load_visual", load)
    fake = FakeProvider([call("look_for", query="powder spray"), Reply("ok")])
    run(fake)
    reply = json.dumps(fake.requests[1]["messages"])
    assert "1 of 2 have a frame index made with another CLIP model" in reply
    assert "no cached frames" not in reply


def test_the_tool_reply_names_both_kinds_of_skipped_sources(clip, monkeypatch) -> None:
    found = lookfor.Found([], searched=1, total=3, best=0, other=1)
    monkeypatch.setattr(lookfor.Finder, "search", lambda *_a, **_k: found)
    fake = FakeProvider([call("look_for", query="powder spray"), Reply("ok")])
    run(fake)
    reply = json.dumps(fake.requests[1]["messages"])
    assert (
        "1 of 3 sources have no cached frames and 1 of 3 have a frame index made with another "
        "CLIP model; neither was searched"
    ) in reply


def test_indexed_looks_only_for_the_cache_file(tmp_path, monkeypatch) -> None:
    here, gone = tmp_path / "a.npz", tmp_path / "missing.npz"
    here.write_bytes(b"")
    paths = {"a.mp4": here, "b.mp4": gone}
    monkeypatch.setattr(V, "cache_path", lambda src, params: paths[Path(src).name])
    assert lookfor.indexed(["b.mp4"]) is False
    assert lookfor.indexed(["b.mp4", "a.mp4"]) is True
    assert lookfor.indexed([]) is False

    def offline(src: Path, params: Any) -> Path:
        raise OSError("offline")

    monkeypatch.setattr(V, "cache_path", offline)
    assert lookfor.indexed(["a.mp4"]) is False  # no key without the file's size and mtime


def test_a_light_frame_index_alone_counts_as_indexed(tmp_path, monkeypatch) -> None:
    """#989: without a CUDA GPU analyze writes only the light index; look_for is offered."""
    light = tmp_path / "light.npz"
    light.write_bytes(b"")
    monkeypatch.setattr(V, "cache_path", lambda src, params: tmp_path / "none.npz")
    monkeypatch.setattr(V, "light_cache_path", lambda src, params=None: light)
    assert lookfor.indexed(["a.mp4"]) is True
    light.unlink()
    assert lookfor.indexed(["a.mp4"]) is False


def test_the_finder_falls_back_to_the_light_index_and_prefers_the_full_one(
    clip, monkeypatch
) -> None:
    full, light = frames(30, range(10, 15)), frames(30, range(20, 25))
    seen: list[str] = []

    def load_visual(src: Path, params: Any = None) -> Any:
        return full if Path(src).as_posix() == B else None

    def load_light(src: Path, params: Any = None) -> Any:
        seen.append(Path(src).as_posix())
        return light

    monkeypatch.setattr(V, "load_visual", load_visual)
    monkeypatch.setattr(V, "load_visual_light", load_light)
    found = lookfor.Finder([A, B]).search("x", 5, [], {A: 30.0, B: 30.0})
    assert found.searched == 2
    assert seen == [A]  # the source with a full index never reads the light one
    starts = {(h.source, round(h.start)) for h, _ in found.hits}
    assert starts == {(A, 20), (B, 10)}


def test_the_index_state_says_why_and_how_to_fix(tmp_path, monkeypatch) -> None:
    weights = tmp_path / "clip.pt"
    monkeypatch.setattr(V.paths, "clip_weights", lambda: weights)
    monkeypatch.setattr(lookfor, "unavailable", lambda: "not available in Cutpoint lite")
    state = lookfor.index_state([A])
    assert state["ok"] is False and state["why"] == lookfor.NO_LITE and state["fix"]
    monkeypatch.setattr(lookfor, "unavailable", lambda: None)
    state = lookfor.index_state([A])
    assert (state["ok"], state["why"], state["fix"]) == (
        False,
        lookfor.NO_WEIGHTS,
        "cutpoint setup --only visual",
    )
    weights.write_bytes(b"x")
    monkeypatch.setattr(lookfor, "indexed", lambda sources: False)
    state = lookfor.index_state([A])
    assert state == {"ok": False, "why": lookfor.WHY_NO_INDEX, "fix": lookfor.FIX_INDEX}
    monkeypatch.setattr(lookfor, "indexed", lambda sources: True)
    assert lookfor.index_state([A]) == {"ok": True, "why": None, "fix": None}


def test_the_unindexed_rules_tell_why_and_what_adds_the_index() -> None:
    text = lookfor.unindexed_rules({"why": "Visual search needs the CLIP weights.", "fix": "do X"})
    assert "Visual search needs the CLIP weights, so" in text and "do X" in text
    assert "find_moments" in text and "look_for" not in text
    assert lookfor.FIX_INDEX in lookfor.unindexed_rules({})


def test_without_frames_the_rules_carry_the_reason_and_the_fix() -> None:
    for why, in_rules, not_in_rules in (
        ("Visual search isn't in Cutpoint lite", lookfor.FIX_LITE_RULES, "FIX-ME"),
        ("Visual search needs the CLIP weights", "FIX-ME", lookfor.FIX_LITE_RULES),
    ):
        p = project()
        p.frame_index = False
        p.index_state = {"ok": False, "why": why, "fix": "FIX-ME"}
        provider = FakeProvider([Reply("Done.")])
        run(provider, proj=p)
        rules = provider.requests[0]["messages"][0]["content"]
        assert f"{why}, so" in rules and in_rules in rules and not_in_rules not in rules


def test_the_lite_install_command_with_a_local_path_stays_out_of_the_rules(monkeypatch) -> None:
    cmd = 'uv pip install --python "/home/u/.venv/bin/python" "cutpoint[events]"'
    monkeypatch.setattr(lookfor.extras, "install_hint", lambda extra: cmd)
    monkeypatch.setattr(lookfor, "unavailable", lambda: "not available in Cutpoint lite")
    state = lookfor.index_state([A])
    assert state["fix"] == cmd  # the page shows the full command
    rules = lookfor.unindexed_rules(state)
    assert lookfor.FIX_LITE_RULES in rules and "/home/u" not in rules
    p = project()
    p.frame_index = False
    p.index_state = state
    provider = FakeProvider([Reply("Done.")])
    run(provider, proj=p)
    assert "/home/u" not in provider.requests[0]["messages"][0]["content"]


def test_look_for_is_offered_only_with_cached_frame_embeddings() -> None:
    for indexed in (True, False):
        proj = project()
        proj.frame_index = indexed
        provider = FakeProvider([Reply("Done.")])
        turn = run(provider, proj=proj)
        sent = provider.requests[0]
        names = [t["function"]["name"] for t in sent["tools"]]
        assert ("look_for" in names) is indexed
        assert ("look_for" in sent["messages"][0]["content"]) is indexed  # the rules too
        assert turn.status == "done"


def test_without_frames_the_json_mode_neither_lists_nor_allows_look_for() -> None:
    proj = project()
    proj.frame_index = False
    provider = FakeProvider(
        [Reply('{"tool": "reply", "text": "ok"}')], caps=Capabilities(False, True, False)
    )
    run(provider, proj=proj)
    req = provider.requests[0]
    assert "look_for" not in req["schema"]["properties"]["tool"]["enum"]
    assert "look_for" not in req["messages"][0]["content"]
    assert "find_moments" in req["messages"][0]["content"]


def test_a_look_for_call_without_frames_is_an_unknown_tool() -> None:
    proj = project()
    proj.frame_index = False
    provider = FakeProvider([call("look_for", query="sunset"), Reply("ok")])
    turn = run(provider, proj=proj)
    results = [m for m in provider.requests[1]["messages"] if m.get("role") == "tool"]
    assert "unknown tool 'look_for'" in results[0]["content"]
    assert not [e for e in turn.events if e.get("name") == "look_for"]


def test_the_event_of_a_failed_search_carries_the_short_reason(clip, monkeypatch) -> None:
    monkeypatch.setattr(V, "load_visual", lambda *_a, **_k: None)
    provider = FakeProvider([call("look_for", query="sunset"), Reply("ok")])
    turn = run(provider)
    ev = next(e for e in turn.events if e.get("name") == "look_for")
    assert ev["error"].startswith("no source of this project") and ev["reason"] == lookfor.NO_INDEX


def test_a_damaged_cache_is_a_miss_not_fatal(clip, monkeypatch) -> None:
    good = V.load_visual

    def load(src: Path, params: Any = None):
        if Path(src).as_posix() == A:
            return None  # a damaged cache loads as a miss
        return good(src)

    monkeypatch.setattr(V, "load_visual", load)
    found = search()
    assert found.searched == 1 and {h.source for h, _ in found.hits} == {B}


def test_a_new_moment_has_the_id_the_page_gives_an_analysis_moment() -> None:
    hit = lookfor.Hit(B, 10.0, 15.0, 0.3)
    cand = lookfor.new_moment(hit, "  powder   spray ")
    assert cand == {
        "id": moments_view({"candidates": [{"source": B, "start": 10.0, "end": 15.0}]})[
            "candidates"
        ][0]["id"],
        "source": B,
        "start": 10.0,
        "end": 15.0,
        "label": "powder spray",
        "score": 100,
        "pool": "look_for",
    }


# -- the tool in a turn ------------------------------------------------------------------------


def look_then_add() -> list[Any]:
    return [
        call("look_for", query="powder spray"),
        call("propose_edit", summary="Add the powder shot", ops=[{"op": "add", "id": "m5"}]),
    ]


def test_a_strong_hit_nobody_covers_becomes_a_moment_the_proposal_can_add(clip) -> None:
    fake = FakeProvider(look_then_add())
    turn = run(fake)
    assert turn.status == "done", turn.error
    step, prop = turn.events
    assert step["name"] == "look_for" and (step["found"], step["new"], step["weak"]) == (4, 1, 1)
    rows = [
        json.loads(line)
        for line in fake.requests[1]["messages"][-1]["content"].splitlines()
        if line.startswith("{")
    ]
    new = next(r for r in rows if r.get("new"))
    assert new["id"] == "m5" and new["file"] == "b.mp4" and (new["start"], new["end"]) == (10, 15)
    assert new["label"] == "powder spray" and new["match"] == 10
    assert new["confidence"] == "strong"
    covered = next(r for r in rows if r["id"] == "m1")
    assert covered["seq"] is None and "new" not in covered and "unconfirmed" not in covered  # c1
    # the others are listed for the model to confirm, never as new moments
    by_id = {r["id"]: r for r in rows}
    assert (by_id["m6"]["confidence"], by_id["m6"]["unconfirmed"]) == ("strong", True)
    assert (by_id["m7"]["confidence"], by_id["m7"]["unconfirmed"]) == ("weak", True)
    assert not any("new" in by_id[k] for k in ("m6", "m7"))
    assert "guesses" in fake.requests[1]["messages"][-1]["content"]
    real = lookfor.moment_id(B, 10.0, 15.0)
    assert prop["ops"] == [{"op": "add", "id": real}]
    assert prop["after"][-1] == {
        "id": real,
        "source": B,
        "start": 10.0,
        "end": 15.0,
        "label": "powder spray",
    }
    # the proposal carries the moment, so the apply route can add it again on a changed sequence
    assert [m["id"] for m in prop["moments"]] == [real]  # not the unconfirmed ones
    assert {c["id"] for c in turn.found} >= {real}  # ... which can still be viewed and added
    assert turn.project.candidates == CANDS  # the project's own list is untouched


def test_the_second_look_reuses_the_moment_and_its_short_id(clip) -> None:
    fake = FakeProvider([call("look_for", query="powder spray"), call("look_for", query="spray")])
    turn = run(fake)
    # the second look finds the first one's moment as a moment (no longer new)
    assert [e["new"] for e in turn.events if e.get("name") == "look_for"] == [1, 0]
    assert len(turn.found) == 3 and turn.table.name(turn.found[0]["id"]) == "m5"


def unsure_ids(turn: session.Turn) -> dict[str, str]:
    """short id -> real id of the guesses the turn found."""
    return {turn.table.name(r): r for r in sorted(turn._unsure)}


def test_a_guess_stays_a_guess_on_the_next_look_and_out_of_find_moments(clip) -> None:
    """F1: an unconfirmed window is no ordinary moment: a second look flags it again, find_moments
    and the up-front table do not list it (its label is the query), and the page is offered it."""
    fake = FakeProvider(
        [
            call("look_for", query="powder spray"),
            call("look_for", query="powder spray"),
            call("find_moments", query="powder spray"),
        ]
    )
    turn = run(fake)
    first, second = ([e for e in turn.events if e.get("name") == "look_for"][i] for i in (0, 1))
    assert first["unconfirmed"] == second["unconfirmed"] == 2
    assert [p["confidence"] for p in first["possible"]] == ["strong", "weak"]
    assert {p["id"] for p in first["possible"]} == set(turn._unsure) and len(turn._unsure) == 2
    assert first["possible"][0]["label"] == "powder spray" and "source" in first["possible"][0]
    rows = [
        json.loads(line)
        for line in fake.requests[2]["messages"][-1]["content"].splitlines()
        if line.startswith("{")
    ]
    flagged = {r["id"] for r in rows if r.get("unconfirmed")}
    assert flagged == set(unsure_ids(turn))  # again flagged, never a plain strong moment
    assert not any(r["id"] in flagged and not r.get("unconfirmed") for r in rows)
    found = fake.requests[3]["messages"][-1]["content"]
    assert all(short not in found for short in flagged) and "m5" in found  # only the new moment
    assert set(unsure_ids(turn).values()).isdisjoint(turn.table.rank)
    msgs = context.build_messages(
        turn.table, [], "powder spray", context.budget(8192), json_tools=[]
    )
    assert all(r not in msgs[1]["content"] for r in unsure_ids(turn).values())


def test_a_guess_cannot_be_added_until_view_moment_showed_it(clip) -> None:
    """F2: the model's add of an unconfirmed window is refused (main ops and suggestions); once
    view_moment returned frames for it, it is allowed."""
    turn = session.Turn(FakeProvider([]), project(), "x")
    turn._tool_look_for({"query": "powder spray"})
    shorts = unsure_ids(turn)
    assert set(shorts) == {"m6", "m7"}
    for short in shorts:
        got, why = turn._checked([{"op": "add", "id": short}])
        assert got is None and "unconfirmed look_for window" in why and short in why
    got, _ = turn._checked([{"op": "add", "id": "m5"}, {"op": "color", "mode": "auto"}])
    assert got is not None and [m["id"] for m in got["moments"]] == [turn.found[0]["id"]]
    turn._viewed.add(shorts["m6"])  # view_moment showed frames of it
    got, why = turn._checked([{"op": "add", "id": "m6"}])
    assert got is not None, why
    assert [m["id"] for m in got["moments"]] == [shorts["m6"]]
    assert turn._checked([{"op": "add", "id": "m7"}])[0] is None  # still unviewed


def test_an_order_on_an_empty_sequence_cannot_add_a_guess(clip) -> None:
    """#1372: the order rewritten into adds goes through the same unconfirmed look_for check."""
    turn = session.Turn(FakeProvider([]), project(segments=[]), "x")
    turn._tool_look_for({"query": "powder spray"})
    short = next(iter(unsure_ids(turn)))
    got, why = turn._checked([{"op": "order", "ids": [short]}])
    assert got is None and "unconfirmed look_for window" in why


def test_a_proposal_with_a_guess_is_refused_and_the_suggestion_is_dropped(clip) -> None:
    fake = FakeProvider(
        [
            call("look_for", query="powder spray"),
            call("propose_edit", summary="Add the guess", ops=[{"op": "add", "id": "m7"}]),
            call(
                "propose_edit",
                summary="Add the powder shot",
                ops=[{"op": "add", "id": "m5"}],
                suggestions=[
                    {"label": "The guess", "ops": [{"op": "add", "id": "m6"}]},
                    {"label": "Green", "ops": [{"op": "color", "mode": "auto"}]},
                ],
            ),
        ]
    )
    turn = run(fake)
    refused = fake.requests[2]["messages"][-1]["content"]
    assert refused.startswith("error: proposal rejected: op 1: m7 is an unconfirmed look_for")
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and [s["summary"] for s in prop["suggestions"]] == ["Green"]
    assert [m["id"] for m in prop["moments"]] == [lookfor.moment_id(B, 10.0, 15.0)]


def test_the_text_tower_is_cached_without_the_image_tower(monkeypatch) -> None:
    """F3: the first look_for caches the CLIP model for text only."""
    torch = pytest.importorskip("torch")

    class FakeClip:
        visual = object()

        def eval(self):
            return self

        def encode_text(self, tokens):
            return torch.ones(len(tokens), 4)

    key = (V.CLIP_ARCH, V.CLIP_PRETRAINED)
    monkeypatch.setitem(sys.modules, "open_clip", SimpleNamespace(get_tokenizer=lambda _a: list))
    monkeypatch.setattr(V, "load_clip", lambda **_k: FakeClip())
    try:
        out = V.text_embeddings(("a query",), save=False)
        assert out.shape == (1, 4) and V._TEXT_MODEL[key][0].visual is None
    finally:
        V._TEXT_MODEL.pop(key, None)


def test_a_failed_look_is_reported_to_the_model_and_the_page(clip, monkeypatch) -> None:
    monkeypatch.setattr(lookfor, "unavailable", lambda: "torch is not installed: lite")
    fake = FakeProvider([call("look_for", query="sunset")])
    turn = run(fake)
    result = fake.requests[1]["messages"][-1]["content"]
    assert result.startswith("error: look_for is not available: torch is not installed")
    assert turn.events[0]["error"].startswith("torch is not installed")
    idle = session.Turn(FakeProvider([]), project(), "hi")
    for bad in ({}, {"query": "  "}, {"query": 3}):
        assert idle._tool_look_for(bad) == ("error: query must be text", False)


def test_nothing_close_says_so_with_the_best_match(clip, monkeypatch) -> None:
    monkeypatch.setattr(V, "load_visual", lambda *_a, **_k: frames(30, []))  # cosine 0 everywhere
    turn = session.Turn(FakeProvider([]), project(), "x")
    text, final = turn._tool_look_for({"query": "rainbow"})
    assert not final and text.startswith("no window matches closely (the best frame is 0/10)")
    assert turn.events[-1]["found"] == 0 and not turn.found


@pytest.mark.parametrize("caps", [Capabilities(True, True), Capabilities(False, True)])
def test_look_for_works_with_tool_calls_and_in_json_mode(clip, caps) -> None:
    if caps.tool_calls:
        fake = FakeProvider(look_then_add(), caps)
    else:
        script = [
            json.dumps({"tool": "look_for", "arguments": {"query": "powder spray"}}),
            json.dumps(
                {
                    "tool": "propose_edit",
                    "arguments": {"summary": "Add it", "ops": [{"op": "add", "id": "m5"}]},
                }
            ),
        ]
        fake = FakeProvider([Reply(t) for t in script], caps)
    turn = run(fake)
    assert turn.status == "done", turn.error
    assert turn.events[-1]["kind"] == "proposal" and turn.events[-1]["moments"]
    system = fake.requests[0]["messages"][0]["content"]
    assert lookfor.RULES in system
    if not caps.tool_calls:
        assert "look_for {query, limit?}" in system
    else:
        assert "look_for" in [t["function"]["name"] for t in fake.requests[0]["tools"]]


def test_the_weak_window_rule_depends_on_whether_the_model_takes_images() -> None:
    images, text = lookfor.rules(True), lookfor.rules(False)
    assert lookfor.RULES in images and lookfor.RULES in text
    assert lookfor.WEAK_IMAGES in images and lookfor.WEAK_TEXT not in images
    assert lookfor.WEAK_TEXT in text and lookfor.WEAK_IMAGES not in text


# -- the color op ------------------------------------------------------------------------------


def apply(*op: dict[str, Any]) -> ops.Outcome:
    return ops.apply_ops([dict(s) for s in SEQ], list(op), CANDS, durations())


@pytest.mark.parametrize(
    ("op", "want"),
    [
        ({"op": "color", "mode": "auto", "strength": 0.8}, {"mode": "auto", "strength": 0.8}),
        ({"op": "color", "mode": "underwater"}, {"mode": "underwater", "strength": None}),
        ({"op": "color", "mode": "auto", "strength": 0}, {"mode": "auto", "strength": 0.0}),
        ({"op": "color", "mode": "off", "strength": 0.5}, {"mode": "off", "strength": None}),
        # the slider moves in 5% steps: the op's strength is rounded to them
        ({"op": "color", "mode": "auto", "strength": 0.83}, {"mode": "auto", "strength": 0.85}),
        ({"op": "color", "mode": "auto", "strength": 0.97}, {"mode": "auto", "strength": 0.95}),
    ],
)
def test_a_color_op_alone_changes_no_row(op: dict, want: dict) -> None:
    out = apply(op)
    assert out.error is None, out.error
    assert out.color == want
    assert out.after == SEQ and all(not r["changes"] for r in out.diff)


@pytest.mark.parametrize(
    ("op", "why"),
    [
        ({"op": "color", "mode": "sepia"}, "mode must be one of off, auto, underwater"),
        ({"op": "color"}, "mode must be one of"),
        ({"op": "color", "mode": "auto", "strength": 1.5}, "from 0 to 1"),
        ({"op": "color", "mode": "auto", "strength": -0.1}, "from 0 to 1"),
        ({"op": "color", "mode": "auto", "strength": "high"}, "a number from 0 to 1"),
        ({"op": "color", "mode": "auto", "strength": True}, "a number from 0 to 1"),
    ],
)
def test_a_bad_color_op_is_refused_with_a_reason(op: dict, why: str) -> None:
    out = apply(op)
    assert out.after is None and out.color is None and why in (out.error or ""), out.error


def test_color_goes_with_other_ops_once_and_a_row_op_error_still_wins() -> None:
    out = apply({"op": "remove", "id": "c3"}, {"op": "color", "mode": "auto"})
    assert out.error is None and out.color == {"mode": "auto", "strength": None}
    assert [r["changes"] for r in out.diff if r["id"] == "c3"] == [["removed"]]
    twice = apply({"op": "color", "mode": "auto"}, {"op": "color", "mode": "off"})
    assert "op 2 (color): only one color op" in (twice.error or "")
    assert apply({"op": "remove", "id": "c1"}, {"op": "color", "mode": "auto"}).color is None


def test_extra_moments_keeps_only_usable_entries() -> None:
    good = {"id": "x", "source": A, "start": 1.0, "end": 2.0}
    junk = [good, {"id": "y"}, "z", {**good, "start": float("nan")}, {**good, "id": 3}]
    assert ops.extra_moments(junk) == [good]
    assert ops.extra_moments(None) == [] and ops.extra_moments({"id": "x"}) == []


@pytest.mark.parametrize(
    ("text", "ruled"),
    [
        ("fix the washed-out colours", True),
        ("remove m2 and turn the color off", True),
        ("could you colour correct it?", True),  # a polite color ask is no advice
        ("can you turn the colour off?", True),
        ("could you boost the saturation?", True),
        ("can it look less washed out?", True),
        ("what does auto color do?", False),  # advice: no rule
        ("why are the colors off?", False),
        ("add the colour commentary bit", False),
        ("add the laugh", False),
        ("Die Farben sind ausgewaschen, korrigier das bitte", True),
        ("les couleurs sont ternes, corrige-les", True),
        ("動画の色がくすんでいるので直して", True),
    ],
)
def test_the_color_rule_is_sent_only_on_a_turn_that_asks_for_a_color_change(
    text: str, ruled: bool
) -> None:
    """#1410: the color op's line and note are a late rule of a color turn, not in the rules of
    every turn; the propose_edit schema still names the op, for requests in other languages,
    in JSON mode too."""
    turn = session.Turn(FakeProvider([]), project(), text)
    sent = turn._messages(False)[0]["content"]
    assert (prompting.COLOR_RULE in sent) is ruled
    assert sent.count('"op": "color"') == int(ruled)
    assert '"op": "color"' not in context.RULES
    assert "color" in str(turn._tools())
    assert (
        "propose_edit {summary, answer?, ops (+color, set_output, rename {id, label})"
        in turn._messages(True)[0]["content"]
    )


def test_a_color_only_proposal_is_a_proposal() -> None:
    fake = FakeProvider(
        [
            call("propose_edit", summary="x", ops=[{"op": "move", "id": "m2", "to": 1}]),
            call(
                "propose_edit",
                summary="Fix the dull colors",
                ops=[{"op": "color", "mode": "auto", "strength": 0.7}],
                suggestions=[
                    {"label": "Underwater", "ops": [{"op": "color", "mode": "underwater"}]},
                    {"label": "Nothing", "ops": [{"op": "move", "id": "m1", "to": 1}]},
                ],
            ),
        ]
    )
    turn = run(fake)
    assert "leave the sequence as it is" in fake.requests[1]["messages"][-1]["content"]
    prop = turn.events[-1]
    assert prop["color"] == {"mode": "auto", "strength": 0.7} and "moments" not in prop
    assert [s["color"] for s in prop["suggestions"]] == [{"mode": "underwater", "strength": None}]
    assert prop["after"] == SEQ


# -- routes ------------------------------------------------------------------------------------

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from test_assistant_routes import ask, files, use  # noqa: E402
from test_assistant_routes import proj as proj  # noqa: E402

BASE = "/api/projects/cli/assistant"


def test_a_color_change_is_applied_recorded_and_reverted(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj
) -> None:
    p, seq, _ = proj
    use(
        monkeypatch,
        FakeProvider(
            [
                call(
                    "propose_edit",
                    summary="Grade it",
                    ops=[{"op": "color", "mode": "auto", "strength": 0.8}],
                ),
                call(
                    "propose_edit",
                    summary="Underwater",
                    ops=[{"op": "color", "mode": "underwater"}],
                ),
            ]
        ),
    )
    prop = ask(ui_client, "colors are dull", seq)["events"][0]
    off = {"mode": "off", "strength": 0.6}
    before = files(p)
    entry = ui_client.post(
        f"{BASE}/proposals/{prop['id']}/applied", json={"segments": seq, "color": off}
    ).json()
    assert entry["color"] == {"before": off, "after": {"mode": "auto", "strength": 0.8}}
    assert entry["after"] == seq and all(not r["changes"] for r in entry["diff"])
    assert files(p) != before  # the history was written; review.json never is
    assert not (p / "ui" / "review.json").exists()

    # a strength the op left out stays what the page has; an old page (no color) records none
    second = ask(ui_client, "underwater", seq)["events"][0]
    kept = ui_client.post(
        f"{BASE}/proposals/{second['id']}/applied",
        json={"segments": seq, "color": {"mode": "auto", "strength": 0.8}},
    ).json()
    assert kept["color"]["after"] == {"mode": "underwater", "strength": 0.8}
    old = ui_client.post(f"{BASE}/proposals/{second['id']}/applied", json={"segments": seq}).json()
    assert old["color"] == {"before": None, "after": {"mode": "underwater", "strength": 1.0}}

    # revert: previewed with the Color it puts back, unless the page is already there
    now = {"mode": "auto", "strength": 0.8}
    rev = ui_client.post(
        f"{BASE}/history/{entry['id']}/revert", json={"segments": seq, "color": now}
    )
    assert rev.status_code == 200, rev.text
    assert rev.json()["color"] == off and rev.json()["after"] == seq
    same = ui_client.post(
        f"{BASE}/history/{entry['id']}/revert", json={"segments": seq, "color": off}
    )
    assert same.status_code == 409 and "already as it was" in same.json()["detail"]
    done = ui_client.post(
        f"{BASE}/proposals/{rev.json()['id']}/applied",
        json={"segments": seq, "base_key": rev.json()["base_key"], "color": now},
    ).json()
    assert done["color"] == {"before": now, "after": off}


def test_the_page_color_is_checked_before_it_is_recorded(
    ui_client: TestClient, monkeypatch, proj
) -> None:
    _, seq, _ = proj
    use(
        monkeypatch,
        FakeProvider(
            [call("propose_edit", summary="Grade", ops=[{"op": "color", "mode": "auto"}])]
        ),
    )
    prop = ask(ui_client, "grade", seq)["events"][0]
    for junk in ("auto", {"mode": "sepia", "strength": 1}, {"mode": "auto", "strength": 7}, 5):
        got = ui_client.post(
            f"{BASE}/proposals/{prop['id']}/applied", json={"segments": seq, "color": junk}
        ).json()
        assert got["color"]["before"] is None


def test_a_look_for_moment_is_added_persisted_and_rebased(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj
) -> None:
    p, seq, ids = proj
    src = seq[0]["source"]
    path = Path(src).as_posix()
    monkeypatch.setattr(lookfor, "unavailable", lambda: None)
    monkeypatch.setattr(lookfor, "indexed", lambda _sources: True)
    monkeypatch.setattr(V, "load_visual", lambda s, params=None: frames(100, range(70, 75)))
    monkeypatch.setattr(V, "text_embeddings", lambda *_a, **_k: TEXT[None])
    use(
        monkeypatch,
        FakeProvider(
            [
                call("look_for", query="sunset over the peaks"),
                call("propose_edit", summary="Add the sunset", ops=[{"op": "add", "id": "m4"}]),
            ]
        ),
    )
    turn = ask(ui_client, "find a sunset", seq)
    step, prop = turn["events"]
    assert step["name"] == "look_for" and step["new"] == 1, path
    real = lookfor.moment_id(src, 70.0, 75.0)
    assert [m["id"] for m in prop["moments"]] == [real]
    assert prop["after"][-1]["id"] == real and prop["after"][-1]["label"] == "sunset over the peaks"
    # the saved chat has the moment: the proposal still applies after a restart ...
    saved = ai_store.find_proposal(p, prop["id"])
    assert saved is not None and saved[1]["moments"] == prop["moments"]
    # ... and on a changed sequence, where its ops run again (the analysis has no such moment)
    url = f"{BASE}/proposals/{prop['id']}/applied"
    moved = ui_client.post(url, json={"segments": seq[1:]}).json()
    assert moved["rebased"] is True and [s["id"] for s in moved["after"]] == [ids[1], real]
    plain = ui_client.post(url, json={"segments": seq}).json()
    assert plain["rebased"] is False and plain["after"] == prop["after"]
    # the saved sequence of a review accepts it
    entries = ui_client.app.state.sources.entries(p)
    assert (
        ui.validate_segments(plain["after"], entries, ui_client.app.state.media) == plain["after"]
    )


def test_the_frame_index_is_one_cache_file_whatever_the_option(tmp_path, monkeypatch) -> None:
    """``--visual-index`` changes no cache key: a run with it off leaves the file, a run with it
    on reads it (no model is built) and look_for sees it."""
    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    path = V.cache_path(video, V.VisualParams())
    assert V.cache_path(video, V.VisualParams(hwaccel=False, batch=4)) == path
    path.parent.mkdir(parents=True, exist_ok=True)
    assert lookfor.indexed([str(video)]) is False
    np.savez_compressed(
        path,
        t=np.arange(2, dtype=np.float32),
        emb=np.zeros((2, 3, 768), np.float16),
        det=np.zeros((0, 7), np.float32),
        box_emb=np.zeros((0, 768), np.float16),
        box_idx=np.zeros(0, np.int64),
    )

    def built(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a cached source builds no model")

    monkeypatch.setattr(V, "VisualModels", built)
    assert V.run_layer([video], V.VisualParams()) == {"cached": 1, "computed": 0}
    assert lookfor.indexed([str(video)]) is True


def test_a_found_moment_takes_the_id_the_page_gives_its_span(tmp_path: Path) -> None:
    """A435: the AI Chat's found moments and the page's moments share one id rule."""
    from cutpoint import segments  # noqa: PLC0415

    src = str(tmp_path / "a.mp4")
    assert lookfor.moment_id is segments.moment_id is ui.moment_id
    got = segments.moment_id(src, 10, 15.5)
    assert got == segments.span_id(os.path.realpath(src), 10.0, 15.5)
    assert len(got) == 12 and got != segments.moment_id(src, 10, 15.6)
