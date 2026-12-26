"""The AI Chat's ``snap`` op (cuts moved to sentence ends): the model is told of it in its
propose tool alone (no reading, no rule, no snap of code's); its proposal applies as any other,
and one with nothing to move ends with a plain line of why, no proposal.

The model is a :class:`FakeProvider`; the planner plans the raw ranges (``_Talk``).
"""

from __future__ import annotations

from typing import Any

import pytest

from assistant_helpers import A
from cutpoint.assistant import ops
from cutpoint.assistant.providers import Reply
from test_assistant_fit_to import _kinds, _part_turn, _proposed, _Talk
from test_assistant_tighten import word

TEXT = "make every cut land at the end of a sentence"
# in each clip k1-k12 (80n to 80n+50 s of A) a sentence ends at 80n+47.5 s and the next one runs
# over the clip's end: the snap moves each end 2.25 s earlier, to the breath after it
SAID = [
    w
    for n in range(1, 13)
    for w in (
        word(80.0 * n + 1, 80.0 * n + 2, "Hi."),
        word(80.0 * n + 45, 80.0 * n + 47.5, "there."),
        word(80.0 * n + 48, 80.0 * n + 52, "and"),
    )
]
# ... the sentence ends before each clip's end, the next one starts after it: nothing to move
SAID_AT_ENDS = [
    w
    for n in range(1, 13)
    for w in (word(80.0 * n + 1, 80.0 * n + 2, "Hi."), word(80.0 * n + 45, 80.0 * n + 49, "there."))
]
TRIMS = [{"op": "trim", "id": "m3", "end": 280.0}, {"op": "trim", "id": "m4", "start": 330.0}]
TEXT_ONLY = Reply("The cuts are fine as they are.", [], {"role": "assistant"})


def _turn(*replies: Reply, said: Any = SAID) -> tuple[Any, Any]:
    return _part_turn(TEXT, None, *replies, planner=_Talk({A: said}))


def test_the_op_is_listed_and_an_unknown_op_names_it() -> None:
    assert "snap" in ops.OPS
    err = ops.apply_ops([], [{"op": "bogus"}], [], {}).error
    assert err is not None and "snap" in err


def test_the_model_s_snap_applies_with_the_op_s_line() -> None:
    fake, turn = _turn(_proposed({"op": "snap"}))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
    proposal = turn.view()["events"][0]
    assert proposal["ops"] == [{"op": "snap"}]
    assert proposal["summary"].startswith("Done Snapped 12 cuts"), proposal["summary"]
    assert all(r["end"] == r["start"] + 47.75 and r["sticky_end"] for r in proposal["after"])


@pytest.mark.parametrize(
    ("said", "op", "line"),
    [
        (
            [],
            {"op": "snap"},
            "No cut was moved: the clips have no transcript, so there is no sentence end to "
            "snap to.",
        ),
        (
            SAID_AT_ENDS,
            {"op": "snap"},
            "No cut was moved: every cut of the clips already lands at a sentence end.",
        ),
        (
            SAID,
            {"op": "snap", "max_move": 1},
            "No cut was moved: no sentence end within 1 s of a cut of the clips that it can "
            "move to; 1 already landed on one.",
        ),
    ],
)
def test_a_snap_with_nothing_to_move_ends_the_turn_with_a_plain_line(
    said: Any, op: dict[str, Any], line: str
) -> None:
    """A snap alone with nothing to move ends the turn: one reply with the op's reason in
    plain words (:func:`cutpoint.assistant.offers.snap_said`), no proposal, and the model is not
    asked again, so the trims it would guess next are never made."""
    fake, turn = _turn(_proposed(op), _proposed(*TRIMS), said=said)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1
    assert [(e["kind"], e.get("text")) for e in turn.view()["events"]] == [("reply", line)]


@pytest.mark.parametrize(
    ("ops_", "said", "page"),
    [
        # a snap beside other ops, or a second snap (the first moved 12 ends, the second finds
        # nothing left): the page's line is the op's reason without its words to the model
        (
            [{"op": "remove", "id": "m5"}, {"op": "snap"}],
            [],
            "op 2 (snap): the clips have no transcript, so there is no sentence end to snap to",
        ),
        (
            [{"op": "snap", "edges": "end"}, {"op": "snap", "edges": "start"}],
            SAID,
            "op 2 (snap): no sentence end within 8 s of a cut of the clips that it can move to; "
            "1 already landed on one",
        ),
        # a snap alone that does not validate: not "nothing to move"
        ([{"op": "snap", "max_move": 99}], SAID, None),
        ([{"op": "snap", "to": "word_end"}], SAID, None),
        ([{"op": "snap", "ids": ["m99"]}], SAID, None),
    ],
)
def test_a_snap_beside_other_ops_or_that_does_not_validate_is_sent_back(
    ops_: list[dict[str, Any]], said: Any, page: str | None
) -> None:
    """These stay ordinary refused proposals: a muted line on the page and the model told the
    whole error, to fix the ops. The user never reads the op's words to the model."""
    fake, turn = _turn(_proposed(*ops_), TEXT_ONLY, said=said)
    assert turn.status == "done", turn.error
    assert len(fake.requests) >= 2
    events = turn.view()["events"]
    assert events[0]["kind"] == "rejected", events
    assert "tell the user" not in events[0]["text"] and "No cut was moved" not in events[0]["text"]
    if page is not None:
        assert events[0]["text"] == page
        assert "tell the user" in str(fake.requests[1]["messages"])
