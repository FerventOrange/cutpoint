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
def test_a_snap_with_nothing_to_move_ends_with_a_plain_line_and_no_proposal(
    said: Any, op: dict[str, Any], line: str
) -> None:
    """The existing path of a refused proposal: the page gets a muted line (here the op's
    reason in plain words, :func:`cutpoint.assistant.offers.snap_said`), the model the op's error to fix or tell;
    nothing of the proposal is shown. Its text answer (after the one nudge) ends the turn."""
    fake, turn = _turn(_proposed(op), TEXT_ONLY, TEXT_ONLY, said=said)
    assert turn.status == "done", turn.error
    events = turn.view()["events"]
    assert [e["kind"] for e in events] == ["rejected", "reply"], events
    assert events[0]["text"] == line
    assert "tell the user" in str(fake.requests[1]["messages"])  # the model has the error
