"""``scripts/intent_eval.py``, the check of AI Chat's model reading of a message (#1167): the
per-field agreement of the model, the regexes and the merge, with a scripted reader."""

from __future__ import annotations

import pytest

from conftest import load_script
from cutpoint.assistant.intent import Intent

pytestmark = pytest.mark.script
ie = load_script("intent_eval")


class Reader:
    """Reads every message as ``answers`` give it (None: no usable reply)."""

    def __init__(self, answers: dict[str, Intent | None]) -> None:
        self.answers = answers

    def read(self, text: str) -> Intent | None:
        return self.answers.get(text)


def test_each_reading_is_scored_per_field() -> None:
    cases = [
        ("mach daraus ein 90-Sekunden-Video", {"target_seconds": 90, "edit": True}),
        ("make it about 2 minutes", {"target_seconds": 120, "edit": True}),
    ]
    reader = Reader({cases[0][0]: Intent(target_seconds=89.0, edit=True)})  # within 2%
    data = ie.summary(ie.read_all(reader, cases))
    assert data["usable"] == 1 and data["messages"] == 2
    target = data["fields"]["target_seconds"]
    assert target == {"model": 0.5, "regex": 0.5, "merged": 1.0}
    assert data["wrong"] == []


def test_every_case_names_only_known_fields() -> None:
    assert len(ie.CASES) >= 20
    for _text, fields in ie.CASES:
        assert set(fields) <= set(ie.FIELDS)


def test_bound_and_color_cases_are_read_against_the_merge() -> None:
    from cutpoint.assistant.intent import AT_MOST, BOUNDS  # noqa: PLC0415

    assert {f.get("length_bound", "about") for _t, f in ie.CASES} == set(BOUNDS)
    assert any(f.get("color") for _t, f in ie.CASES)
    cases = [
        ("keep it under 90 seconds", {"target_seconds": 90, "length_bound": AT_MOST, "edit": True})
    ]
    reader = Reader({cases[0][0]: Intent(90.0, edit=True, length_bound=AT_MOST)})
    data = ie.summary(ie.read_all(reader, cases))
    assert data["fields"]["length_bound"]["merged"] == 1.0 and data["wrong"] == []
