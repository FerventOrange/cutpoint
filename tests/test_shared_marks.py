"""The shared transcript-heading parser and dialogue-stretch marks (#1497)."""

from __future__ import annotations

import pytest

from cutpoint.dialogue_mark import has_dialogue_nomination, is_nominated_dialogue, is_widened
from cutpoint.transcript_head import heading_path


@pytest.mark.parametrize(
    ("line", "path"),
    [
        ("# /v/a.mp4", "/v/a.mp4"),
        ("# /v/a.mp4 (from 00:20:00.0)", "/v/a.mp4"),
        ("# /v/a.mp4 (from 01:02:03)", "/v/a.mp4"),
        ("# D:\\v\\a.mp4 (from 30)", "D:\\v\\a.mp4"),
        ("# /v/a (from 1).mp4", "/v/a (from 1).mp4"),  # only a trailing suffix goes
        ("# /v/a.mp4 (from x)", "/v/a.mp4 (from x)"),
        ("# ", ""),
        ("#/v/a.mp4", None),
        ("[a.mp4 00:00:01.0-00:00:02.0] hi", None),
        (" # /v/a.mp4", None),
        ("", None),
    ],
)
def test_heading_path(line: str, path: str | None) -> None:
    assert heading_path(line) == path


def cand(nominated=None, **kw):
    return {"signals": {"events": {"nominated": nominated}}, **kw}


@pytest.mark.parametrize(
    ("c", "nominated", "widened"),
    [
        ({}, False, False),
        ({"signals": None}, False, False),
        ({"signals": {"events": None}}, False, False),
        (cand(None), False, False),
        (cand([]), False, False),
        (cand(["dialogue-funny"]), True, False),
        (cand(["laughter", "dialogue-talk"]), True, False),
        (cand(["laughter", "dialogue"]), False, False),  # no dash: not a stretch's mark
        (cand(["Dialogue-x"]), False, False),  # case matters
        (cand([7, None]), False, False),  # entries are str()'d, never raise
        ({"widened_from": {"start": 1, "end": 2}}, False, True),
        ({"widened_from": {}}, False, False),  # an empty record is no widening
        ({"widened_from": None}, False, False),
        (cand(["dialogue-x"], widened_from={"start": 1}), True, True),
        ({"label": "dialogue-x", "dialogue_title": "T"}, False, False),
    ],
)
def test_marks(c, nominated: bool, widened: bool) -> None:
    assert is_nominated_dialogue(c) is nominated
    assert is_widened(c) is widened


def test_has_dialogue_nomination_takes_any_iterable() -> None:
    assert has_dialogue_nomination(iter(["x", "dialogue-a"]))
    assert not has_dialogue_nomination(())
