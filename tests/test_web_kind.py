"""The kind the Moments grid shows (moments_view's ``moment_kind``) is the one AI Chat names
(pacing.moment_kind): the server computes it, the page only reads it."""

from pathlib import Path

import pytest

from cutpoint.assistant import pacing
from cutpoint.moments import moments_view, project_transcript

SRC = "/footage/clip.mp4"


def _kind(cand: dict, events: dict | None = None, transcript: str = "") -> str:
    view = moments_view({"candidates": [{"source": SRC, **cand}]}, events, transcript)
    return view["candidates"][0]["moment_kind"]


def test_moments_view_names_a_kind_only_with_the_transcript():
    hl = {"candidates": [{"source": SRC, "start": 1.0, "end": 9.0, "label": "laugh"}]}
    assert "moment_kind" not in moments_view(hl)["candidates"][0]
    assert moments_view(hl, None, "")["candidates"][0]["moment_kind"] == pacing.FUNNY


@pytest.mark.parametrize(
    ("cand", "kind"),
    [
        ({"pool": "visual", "kind": "view"}, pacing.SCENIC),
        ({"pool": "visual", "kind": "cruise", "transcript": ""}, pacing.ACTION),
        ({"label": "Banter", "kind": "crew"}, pacing.ACTION),
        ({"label": "Banter at speed"}, pacing.DIALOGUE),  # no label word makes it action
        ({"label": "ski-moment", "signals": {"laughter": 0.55}}, pacing.FUNNY),
        ({"label": "ski-moment", "signals": {"laughter": 0.45}, "transcript": "a b c d e"}, pacing.DIALOGUE),
        ({"label": "ski-moment", "signals": {"laughter": 0.6, "crash": 0.9}}, pacing.ACTION),
        ({"transcript": "wow"}, pacing.ACTION),
        ({"label": "laugh", "crash": {"confidence": 0.4}, "crash_forced": False}, pacing.FUNNY),
        ({"label": "x", "kind": "wipeout"}, pacing.CRASH),
        ({"label": "x", "must_include": True, "crash": {"confidence": 0.9}}, pacing.CRASH),
    ],
)  # fmt: skip
def test_moments_view_kind_follows_pacing(cand, kind):
    assert _kind({"start": 10.0, "end": 18.0, **cand}) == kind


def test_a_cue_only_an_events_vlm_window_gives_names_the_kind():
    cand = {"start": 10.0, "end": 18.0, "label": "ski-moment", "transcript": ""}
    window = {"source": SRC, "start": 9.0, "end": 19.0, "label": "w", "funny_score": 8}
    assert _kind(cand) == pacing.ACTION
    assert _kind(cand, {"windows": [window]}) == pacing.FUNNY


def test_speech_over_a_moment_counts_from_the_transcript_lines_around_it():
    cand = {"start": 10.0, "end": 18.0, "label": "ski-moment", "transcript": "oh no"}
    said = "[clip.mp4 00:00:09.0-00:00:12.0] oh no we are going down now\n"
    assert _kind(cand) == pacing.ACTION
    assert _kind(cand, transcript=said) == pacing.DIALOGUE


def test_project_transcript_reads_the_file_and_is_empty_without_one(tmp_path: Path):
    assert project_transcript(tmp_path) == ""
    (tmp_path / "transcript.txt").write_text("\ufeff[a.mp4 00:00:01.0-00:00:02.0] hi\n", "utf-8")
    assert project_transcript(tmp_path) == "[a.mp4 00:00:01.0-00:00:02.0] hi\n"


def test_a_moment_made_from_a_talk_stretch_is_dialogue_whatever_its_title_says():
    cand = {
        "label": "fast-run-again",
        "dialogue_title": "Fast Run Again",
        "signals": {"events": {"nominated": ["dialogue-funny"]}},
    }
    assert pacing.moment_kind("Fast Run Again", cand, {}, lambda: False) == pacing.DIALOGUE
    untitled = {"label": "dialogue-funny", "signals": {"events": {"nominated": ["dialogue-story"]}}}
    assert pacing.moment_kind("dialogue-funny", untitled, {}, lambda: False) == pacing.DIALOGUE


def test_a_moment_a_stretch_only_widened_keeps_its_own_type():
    widened = {
        "label": "fast-run-again",  # the title's slug: "fast" and "run" are not its type
        "dialogue_title": "Fast Run Again",
        "widened_from": {"label": "laughter"},
        "signals": {"events": {}},
    }
    assert pacing.moment_kind("Fast Run Again", widened, {}, lambda: False) == pacing.FUNNY
    plain = {**widened, "widened_from": {"label": "ski-moment"}}
    assert pacing.moment_kind("Fast Run Again", plain, {}, lambda: False) == pacing.ACTION


def test_a_moment_an_events_vlm_window_named_is_judged_by_the_label_it_had():
    base = {"signals": {"events": {}}}
    titled = {
        **base,
        "label": "x-banter",
        "label_before_vlm": "gaming-moment",
        "label_vlm": "x-banter",
    }
    assert pacing.moment_kind("x-banter", titled, {}, lambda: False) == pacing.ACTION
    plain = {**base, "label": "x-banter"}  # no VLM rename: "banter" is a talk word
    assert pacing.moment_kind("x-banter", plain, {}, lambda: False) == pacing.DIALOGUE
    funny = {**titled, "label_before_vlm": "laughter", "label": "calm-view"}
    assert pacing.moment_kind("calm-view", funny, {}, lambda: False) == pacing.FUNNY
