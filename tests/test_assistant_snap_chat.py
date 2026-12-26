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
# ... the next sentence ("Then we go.") starts 1.5 s before each clip's start, which is
# mid-sentence: the snap moves it to that sentence's start; the end as in SAID
SAID_MID_START = [
    w
    for n in range(1, 13)
    for w in (
        word(80.0 * n - 4, 80.0 * n - 2, "said."),
        word(80.0 * n - 1.5, 80.0 * n - 0.8, "Then"),
        word(80.0 * n + 0.3, 80.0 * n + 0.9, "we"),
        word(80.0 * n + 1, 80.0 * n + 2, "go."),
        word(80.0 * n + 45, 80.0 * n + 47.5, "there."),
        word(80.0 * n + 48, 80.0 * n + 52, "and"),
    )
]
# ... a sentence ends 2 s into each clip and 10 s after its end (one long word over the end): no
# end in reach of 8 s; every start already lands at a sentence start
SAID_FAR = [
    w
    for n in range(1, 13)
    for w in (word(80.0 * n + 1, 80.0 * n + 2, "Hi."), word(80.0 * n + 3, 80.0 * n + 60, "so."))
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
    "fields",
    [{"edges": "end"}, {"direction": "later", "max_move": 99, "to": "word_end"}],
)
def test_the_model_s_snap_fields_are_dropped_so_both_edges_move(fields: dict[str, Any]) -> None:
    """#2173: a model read "land at the end of a sentence" as edges "end" (and set a reach
    unasked), so a start mid-sentence stayed. The chat's snap is the default one: its other
    fields never reach the op (an invalid one is no error), both edges move within 8 s."""
    fake, turn = _turn(_proposed({"op": "snap", **fields}), said=SAID_MID_START)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
    proposal = turn.view()["events"][0]
    assert proposal["ops"] == [{"op": "snap"}]
    for r in proposal["after"]:
        n = int(r["id"][1:])
        assert r["start"] < 80.0 * n - 1.5 and r["sticky_start"], r  # before "Then"
        assert r["end"] == 80.0 * n + 47.75 and r["sticky_end"], r


@pytest.mark.parametrize(
    "split",
    [
        [{"op": "snap", "ids": ["m5"]}, {"op": "snap", "ids": ["m3", "m5"]}],
        [{"op": "snap", "id": "m5"}, {"op": "snap", "id": "m3"}],  # as qwen3.5 split it
    ],
)
def test_several_snaps_naming_clips_are_one_snap_over_their_clips(
    split: list[dict[str, Any]],
) -> None:
    """#2173: a model split one request into a snap per clip; a later one found nothing left
    and the whole proposal was refused. Several snaps are one, over the clips they name."""
    fake, turn = _turn(_proposed(*split))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
    proposal = turn.view()["events"][0]
    assert proposal["ops"] == [{"op": "snap", "ids": ["k5", "k3"]}]  # in the order first seen
    moved = [r["id"] for r in proposal["after"] if r.get("sticky_end")]
    assert moved == ["k3", "k5"]
    assert all(r["end"] == r["start"] + 47.75 for r in proposal["after"] if r["id"] in moved)
    assert proposal["summary"].startswith("Done Snapped 2 cuts"), proposal["summary"]


@pytest.mark.parametrize(
    "split",
    [
        [{"op": "snap", "edges": "end"}, {"op": "snap", "edges": "start"}],
        [{"op": "snap", "ids": ["m3"]}, {"op": "snap"}],
    ],
)
def test_several_snaps_one_of_all_clips_are_one_plain_snap(split: list[dict[str, Any]]) -> None:
    """If one of them names no clip, the one snap is over every clip, both edges."""
    fake, turn = _turn(_proposed(*split), said=SAID_MID_START)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
    proposal = turn.view()["events"][0]
    assert proposal["ops"] == [{"op": "snap"}]
    for r in proposal["after"]:
        n = int(r["id"][1:])
        assert r["start"] < 80.0 * n - 1.5 and r["sticky_start"], r
        assert r["end"] == 80.0 * n + 47.75 and r["sticky_end"], r


def test_snaps_beside_another_op_keep_the_model_s_order() -> None:
    """Snaps are one only alone (#2173 review F7): here the three ops run as written, so the
    second snap measures k3 after the shorten left its end sticky and finds nothing to move: the
    proposal is refused at op 3 and sent back. Made one snap before the shorten, it applied."""
    split = [
        {"op": "snap", "ids": ["m4"], "edges": "end"},
        {"op": "shorten", "seconds": 10, "ids": ["m3"]},
        {"op": "snap", "ids": ["m3"]},
    ]
    fake, turn = _turn(_proposed(*split), TEXT_ONLY)
    assert turn.status == "done", turn.error
    assert len(fake.requests) >= 2
    events = turn.view()["events"]
    assert events[0]["kind"] == "rejected" and "proposal" not in _kinds(turn), events
    assert events[0]["text"] == (
        "op 3 (snap): every cut of the clips named already lands at a sentence end; 1 sticky "
        "edge left where it is"
    )


def test_a_snap_beside_a_remove_stays_two_ops() -> None:
    fake, turn = _turn(_proposed({"op": "remove", "id": "m5"}, {"op": "snap"}))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
    proposal = turn.view()["events"][0]
    assert [op["op"] for op in proposal["ops"]] == ["remove", "snap"]
    assert len(proposal["after"]) == 11
    assert all(r["end"] == r["start"] + 47.75 for r in proposal["after"])


IDLE = [
    (
        SAID_AT_ENDS,
        [{"op": "snap", "id": "m3"}, {"op": "snap", "ids": ["m5"]}, {"op": "snap", "id": "m4"}],
        "No cut was moved: every cut of the clips named already lands at a sentence end.",
    ),
    (
        [],
        {"op": "snap"},
        "No cut was moved: the clips have no transcript, so there is no sentence end to snap to.",
    ),
    (
        SAID_AT_ENDS,
        {"op": "snap"},
        "No cut was moved: every cut of the clips already lands at a sentence end.",
    ),
    (
        SAID_FAR,
        {"op": "snap"},
        "No cut was moved: no sentence end within 8 s of a cut of the clips that it can "
        "move to; 12 already landed on one.",
    ),
]


@pytest.mark.parametrize(("said", "op", "line"), IDLE)
def test_a_snap_with_nothing_to_move_ends_the_turn_with_a_plain_line(
    said: Any, op: dict[str, Any] | list[dict[str, Any]], line: str
) -> None:
    """A snap alone (or several, which are one) with nothing to move ends the turn: one reply
    with the op's reason in plain words (:func:`cutpoint.assistant.offers.snap_said`), no
    proposal, and the model is not asked again, so the trims it would guess next are never
    made."""
    fake, turn = _turn(
        _proposed(*(op if isinstance(op, list) else [op])), _proposed(*TRIMS), said=said
    )
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1
    assert [(e["kind"], e.get("text")) for e in turn.view()["events"]] == [("reply", line)]


@pytest.mark.parametrize(
    ("ops_", "said", "page"),
    [
        # a snap beside other ops (several snaps are one: test_several_snaps_*): the page's
        # line is the op's reason without its words to the model
        (
            [{"op": "remove", "id": "m5"}, {"op": "snap"}],
            [],
            "op 2 (snap): the clips have no transcript, so there is no sentence end to snap to",
        ),
        # a snap alone that does not validate (its other fields are dropped: an unknown clip)
        ([{"op": "snap", "ids": ["m99"]}], SAID, None),
        # an empty ids is the op's error, not "every clip": such snaps are not made one
        (
            [{"op": "snap", "ids": []}, {"op": "snap", "ids": ["m3"]}],
            SAID,
            "op 1 (snap): ids must be a list of moment ids in the sequence",
        ),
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
