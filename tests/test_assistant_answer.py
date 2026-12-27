"""The answer to a question asked with an edit (#1713): propose_edit's ``answer`` is shown as a
reply line before the proposal, whole, never checked for claims and kept in the turn's record,
only above the model's own proposal as it made it (not one code sent back, swapped, filled,
topped up or spread). Text written next to tool calls is never the reply line: local models
write working notes there. An earlier turn's proposal that was not applied says so to later turns.

The model is a :class:`FakeProvider`; the Anthropic adapter runs over the ``Wire`` stub. Every
message and moment is invented.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from assistant_helpers import (
    KEY,
    A,
    FakeProvider,
    Wire,
    _Resp,
    an_reply,
    call,
    project,
    run,
    tool_use,
)
from cutpoint.assistant import intent, ops, providers, session
from cutpoint.assistant.proposing import MAX_SUMMARY
from cutpoint.assistant.providers import AnthropicProvider, Capabilities, Reply, ToolCall

ASK = "do any clips have a jump in them? and reorder it so it flows better"
ANSWER = "Yes: m2 is a jump."
EDIT = "reorder it so it flows better"  # no question
MOVE = [{"op": "move", "id": "m2", "to": 3}]
FLOW = "Reordered so it flows better."


def beside(text: str, *calls: tuple[str, dict[str, Any]]) -> Reply:
    """A reply with ``text`` next to its tool calls, as hosted models write it."""
    raw = [{"function": {"name": n, "arguments": a}} for n, a in calls]
    return Reply(
        text,
        [ToolCall(n, a) for n, a in calls],
        {"role": "assistant", "content": text, "tool_calls": raw},
    )


def shown(turn: session.Turn) -> list[tuple[str, str]]:
    """``(kind, text)`` of the reply and proposal events, in order."""
    return [
        (e["kind"], e.get("text") or e.get("summary"))
        for e in turn.events
        if e["kind"] in ("reply", "proposal")
    ]


def as_json(tool: str, **args: Any) -> Reply:
    return Reply(json.dumps({"tool": tool, "arguments": args}))


# -- the answer field, and never the text beside the calls --------------------------------------


def test_the_answer_is_a_reply_line_before_the_proposal_and_in_the_record() -> None:
    turn = run(FakeProvider([call("propose_edit", summary=FLOW, answer=ANSWER, ops=MOVE)]), ASK)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("reply", ANSWER), ("proposal", FLOW)]
    assert turn.record()["reply"] == f"{ANSWER}\nProposed: {FLOW} (changes: 1 moved)"


SIDE = {
    "beside the proposal": [beside(ANSWER, ("propose_edit", {"summary": FLOW, "ops": MOVE}))],
    "beside an earlier lookup": [
        beside(ANSWER, ("find_moments", {"query": "jump"})),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ],
}


@pytest.mark.parametrize("shape", list(SIDE))
def test_text_beside_the_calls_is_never_the_reply_line(shape: str) -> None:
    turn = run(FakeProvider(SIDE[shape]), ASK)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW)]
    assert turn.record()["reply"] == f"Proposed: {FLOW} (changes: 1 moved)"


def test_working_notes_beside_an_accepted_proposal_are_not_shown() -> None:
    """The local-model shape of the bench: long working notes (a running sum, a rethink, a
    repair after a hidden send-back) next to the calls, then an accepted proposal."""
    notes = (
        "Let's compute a minimal set: m1 12 s + m2 9 s = 21 s, + m4 8 s = 29 s. "
        "Let me rethink: m3 is closer to the target. I should use positions instead of at values. "
    ) * 200
    script = [
        beside(notes, ("find_moments", {"query": "jump"})),
        beside(notes, ("propose_edit", {"summary": FLOW, "ops": MOVE})),
    ]
    turn = run(FakeProvider(script), ASK)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW)]
    assert "rethink" not in turn.record()["reply"]


def test_an_answer_inside_the_summary_stays_as_it_was() -> None:
    turn = run(FakeProvider([call("propose_edit", summary=f"{ANSWER} {FLOW}", ops=MOVE)]), ASK)
    assert shown(turn) == [("proposal", f"{ANSWER} {FLOW}")]
    assert turn.record()["reply"] == f"Proposed: {ANSWER} {FLOW} (changes: 1 moved)"


def test_a_summary_with_the_ops_changes_lists_them_once_in_the_record() -> None:
    """A false claim gets the ops' changes after the summary (_finished); the record does not
    add them again."""
    summary = f"Added the jump m2 and reordered for flow. {ANSWER}"
    turn = run(FakeProvider([call("propose_edit", summary=summary, ops=MOVE)]), ASK)
    ((kind, text),) = shown(turn)
    assert kind == "proposal" and text.endswith("(Changes: 1 moved; 24 s in all.)")
    assert turn.record()["reply"] == f"Proposed: {text}"
    assert "(changes:" not in turn.record()["reply"]


def test_json_mode_takes_the_answer_field() -> None:
    fake = FakeProvider(
        [as_json("propose_edit", summary=FLOW, answer=ANSWER, ops=MOVE)], Capabilities(False, True)
    )
    turn = run(fake, ASK)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("reply", ANSWER), ("proposal", FLOW)]
    assert "answer?" in fake.requests[0]["messages"][0]["content"]  # the JSON tool line


def test_the_tool_offers_an_optional_answer() -> None:
    fake = FakeProvider([call("propose_edit", summary=FLOW, ops=MOVE)])
    run(fake, ASK)
    (tool,) = [t for t in fake.requests[0]["tools"] if t["function"]["name"] == "propose_edit"]
    params = tool["function"]["parameters"]
    assert params["properties"]["answer"]["type"] == "string"
    assert "answer" not in params["required"]


# -- never cut, never checked; the summary is cut on its own ---------------------------------------


def test_a_long_answer_is_shown_whole_and_the_summary_is_cut() -> None:
    answer = "Yes. " + "m2 has a jump near its end and it lands cleanly. " * 60
    summary = "Reordered so it flows better: " + "the opening builds and the end lands, " * 20
    turn = run(FakeProvider([call("propose_edit", summary=summary, answer=answer, ops=MOVE)]), ASK)
    (reply, proposal) = shown(turn)
    assert len(answer) > 2000 and reply == ("reply", answer.strip())  # never cut
    assert len(proposal[1]) <= MAX_SUMMARY < len(summary)


def test_the_answer_is_not_checked_for_claims() -> None:
    """Answer sentences about changes not made ("nothing was removed or added") are not claims
    of the proposal: no changes line, no send-back."""
    answer = "No clip has a jump, so nothing was removed and nothing was added."
    fake = FakeProvider([call("propose_edit", summary=FLOW, answer=answer, ops=MOVE)])
    turn = run(fake, ASK)
    assert shown(turn) == [("reply", answer), ("proposal", FLOW)]
    assert len(fake.requests) == 1
    assert not [e for e in turn.events if e["kind"] == "rejected"]


# -- which proposal: only the model's own, as it made it ----------------------------------------


def test_the_answer_field_wins_over_the_text_beside_the_calls() -> None:
    script = [
        beside("Here it is.", ("propose_edit", {"summary": FLOW, "answer": ANSWER, "ops": MOVE}))
    ]
    assert shown(run(FakeProvider(script), ASK)) == [("reply", ANSWER), ("proposal", FLOW)]


def test_the_answer_of_a_rejected_proposal_is_dropped() -> None:
    script = [
        call("propose_edit", summary=FLOW, answer=ANSWER, ops=[{"op": "add", "id": "m99"}]),
        call("propose_edit", summary="", answer="ignored, no summary", ops=MOVE),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ]
    turn = run(FakeProvider(script), ASK)
    assert turn.status == "done", turn.error
    # both were sent back (a bad id, an empty summary): their answers describe them, not the retry
    assert shown(turn) == [("proposal", FLOW)]


def test_the_side_text_and_answer_of_a_rejected_proposal_are_not_the_retrys_reply_line() -> None:
    """The bench shape: one long cut is sent back, the retry trims five clips; the first call's
    answer and the text beside it describe the cut, so the retry's card stands alone."""
    cut = [{"op": "add", "id": "m99"}]  # sent back
    script = [
        beside(
            "I cut 45 s from m1.",
            ("propose_edit", {"summary": "Cut m1", "answer": "One cut.", "ops": cut}),
        ),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ]
    turn = run(FakeProvider(script), ASK)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW)]
    assert "45 s" not in turn.record()["reply"] and "One cut" not in turn.record()["reply"]


def test_the_text_beside_a_propose_edit_call_that_does_not_parse_is_not_the_reply_line() -> None:
    broken = ToolCall("propose_edit", {}, "bad json")
    raw = {"function": {"name": "propose_edit", "arguments": "{"}}
    script = [
        Reply(
            "I cut 45 s from m1.",
            [broken],
            {"role": "assistant", "content": "x", "tool_calls": [raw]},
        ),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ]
    turn = run(FakeProvider(script), ASK)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW)]


def test_a_plain_proposal_without_any_text_gets_no_reply_line() -> None:
    turn = run(FakeProvider([call("propose_edit", summary=FLOW, ops=MOVE)]), ASK)
    assert shown(turn) == [("proposal", FLOW)]
    assert turn.record()["reply"] == f"Proposed: {FLOW} (changes: 1 moved)"


def test_a_long_lookup_with_a_counts_only_summary_keeps_the_answer() -> None:
    """The shape seen with a hosted model (#1713): many transcript lookups, the answer written
    in the answer field, and a proposal whose summary is only counts."""
    counts = "Changes: 1 moved; 24 s in all."
    lookups = [("get_transcript", {"id": f"m{i}"}) for i in (1, 2, 3)]
    script = [
        beside("Let me read them.", *lookups),
        call("get_transcript", id="m1"),
        call("get_transcript", id="m2"),
        call("propose_edit", summary=counts, answer=ANSWER, ops=MOVE),
    ]
    turn = run(FakeProvider(script), ASK)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("reply", ANSWER), ("proposal", counts)]
    assert turn.record()["reply"] == f"{ANSWER}\nProposed: {counts}"  # its counts once


def test_anthropic_text_before_tool_use_is_not_the_reply_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    edit = {"summary": FLOW, "ops": MOVE}
    Wire(
        monkeypatch,
        _Resp({"id": "claude-x"}),
        an_reply({"type": "text", "text": ANSWER}, tool_use("tu1", "propose_edit", **edit)),
    )
    turn = session.Turn(AnthropicProvider("", "", 0, KEY), project(), EDIT)
    turn.start()
    assert turn.done.wait(10)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW)]


def test_a_text_answer_after_a_lookup_is_the_reply_once() -> None:
    script = [beside("Looking.", ("find_moments", {"query": "jump"})), Reply(ANSWER, [], {})]
    turn = run(FakeProvider(script), "do any clips have a jump in them?")
    assert shown(turn) == [("reply", ANSWER)]


# -- an earlier proposal not applied -------------------------------------------------------------


def earlier_turn() -> dict[str, Any]:
    """A finished turn whose proposal adds m1."""
    add = [{"op": "add", "id": "m1", "at": 1}]
    turn = run(FakeProvider([call("propose_edit", summary="Open on the laugh", ops=add)]), ASK)
    return turn.record()


def history(applied: frozenset[str] | None) -> tuple[str, dict[str, Any]]:
    """The earlier turn's reply as the next turn sends it to the model."""
    saved = earlier_turn()
    fake = FakeProvider([Reply("ok", [], {})])
    proj = dataclasses.replace(project(), applied=applied)
    turn = session.Turn(fake, proj, "go on", [saved])
    turn.start()
    assert turn.done.wait(10)
    (sent,) = [m["content"] for m in fake.requests[0]["messages"] if m["role"] == "assistant"]
    return sent, saved


def test_an_earlier_proposal_not_applied_says_so_with_the_clips_it_added() -> None:
    sent, saved = history(frozenset({"other"}))
    assert sent == f"{saved['reply']} (not applied; added: m1)"
    assert "not applied" not in saved["reply"]  # chat.json keeps the reply as it was


def test_an_applied_earlier_proposal_or_an_unknown_history_says_nothing() -> None:
    saved = earlier_turn()
    (pid,) = [e["id"] for e in saved["events"] if e["kind"] == "proposal"]
    for applied in (frozenset({pid}), None):
        fake = FakeProvider([Reply("ok", [], {})])
        proj = dataclasses.replace(project(), applied=applied)
        turn = session.Turn(fake, proj, "go on", [saved])
        turn.start()
        assert turn.done.wait(10)
        (sent,) = [m["content"] for m in fake.requests[0]["messages"] if m["role"] == "assistant"]
        assert sent == saved["reply"]


def test_an_applied_suggestion_counts_as_applying_its_proposal() -> None:
    add = [{"op": "add", "id": "m1", "at": 1}]
    edit = {
        "summary": "Open on the laugh",
        "ops": add,
        "suggestions": [{"label": "Move it", "ops": MOVE}],
    }
    saved = run(FakeProvider([call("propose_edit", **edit)]), EDIT).record()
    (prop,) = [e for e in saved["events"] if e["kind"] == "proposal"]
    (sug,) = prop["suggestions"]
    fake = FakeProvider([Reply("ok", [], {})])
    proj = dataclasses.replace(project(), applied=frozenset({sug["id"]}))
    turn = session.Turn(fake, proj, "go on", [saved])
    turn.start()
    assert turn.done.wait(10)
    (sent,) = [m["content"] for m in fake.requests[0]["messages"] if m["role"] == "assistant"]
    assert sent == saved["reply"]


def test_a_proposal_that_adds_nothing_is_just_not_applied() -> None:
    saved = run(FakeProvider([call("propose_edit", summary=FLOW, ops=MOVE)]), ASK).record()
    fake = FakeProvider([Reply("ok", [], {})])
    turn = session.Turn(fake, dataclasses.replace(project(), applied=frozenset()), "go on", [saved])
    turn.start()
    assert turn.done.wait(10)
    (sent,) = [m["content"] for m in fake.requests[0]["messages"] if m["role"] == "assistant"]
    assert sent == f"{saved['reply']} (not applied)"


# -- ranges, code's changes, the nudged reply ---------------------------------------------------


def test_an_earlier_proposal_names_its_moments_and_counts_its_ranges() -> None:
    ops = [
        {"op": "add", "id": "m1", "at": 1},
        {"op": "add_range", "source": A, "start": 80.0, "end": 84.0},
        {"op": "add_range", "source": A, "start": 90.0, "end": 94.0},
    ]
    saved = run(FakeProvider([call("propose_edit", summary="Add three", ops=ops)]), ASK).record()
    fake = FakeProvider([Reply("ok", [], {})])
    turn = session.Turn(fake, dataclasses.replace(project(), applied=frozenset()), "go on", [saved])
    turn.start()
    assert turn.done.wait(10)
    (sent,) = [m["content"] for m in fake.requests[0]["messages"] if m["role"] == "assistant"]
    assert sent.endswith(" (not applied; added: m1 and 2 ranges)")


def test_the_answer_of_a_retry_code_swaps_out_is_not_the_reply_line() -> None:
    """10 s of the 60 s asked is sent back three times; the retry, a worse 4 s with an answer, is
    accepted, but code shows the closest, the 10 s one: the answer describes the 4 s one."""
    laugh = {"id": "k1", "source": A, "start": 0.0, "end": 10.0, "label": "laugh"}
    proj = session.Project([laugh], [], ops.Durations({A: 10.0}, lambda _p: None), "", "key0")
    whole = call("propose_edit", summary="Add the laugh", ops=[{"op": "add", "id": "m1"}])
    part = {"op": "add", "id": "m1", "start": 2.0, "end": 6.0}
    retry = beside(
        "I kept 4 s of the laugh.",
        ("propose_edit", {"summary": "Add part of it", "answer": "Only 4 s fit.", "ops": [part]}),
    )
    turn = run(FakeProvider([whole, whole, whole, retry]), "make it 60 s", proj=proj)
    assert turn.status == "done", turn.error
    proposal = next(e for e in turn.events if e["kind"] == "proposal")
    assert proposal["summary"].startswith("Add the laugh")  # the earlier one was swapped in
    assert [k for k, _ in shown(turn)] == ["proposal"]
    assert "4 s" not in turn.record()["reply"].split("Proposed:")[0]


@pytest.mark.parametrize(
    ("msg", "segments", "filled"),
    [("make it 60 s", None, "lengthened"), ("make it 30 s", [], "added")],
)
def test_the_answer_above_a_proposal_code_tops_up_or_fills_is_not_shown(
    msg: str, segments: list | None, filled: str
) -> None:
    """The model's own short proposal, repeated until it is taken, comes with an answer; code
    lengthens its clips (top-up) or adds clips (fill), so the answer is not about the card."""
    add = call(
        "propose_edit", summary="Add the laugh", answer="One clip.", ops=[{"op": "add", "id": "m1"}]
    )
    proj = project() if segments is None else project(segments=segments)
    turn = run(FakeProvider([add] * 4), msg, proj=proj)
    assert turn.status == "done", turn.error
    events = [e for e in turn.events if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["proposal"] and events[0]["auto"][filled]
    assert "One clip" not in turn.record()["reply"]


class _Mixes:
    """An intent reader that reads every message as asking to mix kinds."""

    def read(self, text: str, cancelled: Any = None) -> intent.Intent:
        return dataclasses.replace(intent.Intent.from_regex(text), mix=True)


def test_the_answer_above_a_proposal_code_spreads_is_not_shown() -> None:
    """6 action clips and 3 laughs in a row with an answer: code spreads the laughs."""
    labels = ["fast"] * 6 + ["laugh"] * 3
    cands = [
        {"id": f"k{i}", "source": A, "start": 10.0 * i, "end": 10.0 * i + 10, "label": label}
        for i, label in enumerate(labels)
    ]
    proj = session.Project(cands, [], ops.Durations({A: 1000.0}, lambda _p: None), "", "key0")
    build = call(
        "propose_edit",
        summary="Build the sequence",
        answer="The laughs come last.",
        ops=[{"op": "add", "id": f"m{i + 1}"} for i in range(len(cands))],
    )
    turn = session.Turn(FakeProvider([build]), proj, "break up the action", reader=_Mixes())
    turn.start()
    assert turn.done.wait(10)
    assert turn.status == "done", turn.error
    events = [e for e in turn.events if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["proposal"]
    assert events[0]["pace"]["moved"] and not events[0].get("auto")


def test_a_nudged_text_is_never_the_reply_line_of_the_proposal_after_it() -> None:
    """The bench shape: the text reply says no change is made, gets the nudge, and the model then
    proposes a trim; the text would contradict the card."""
    said = "The edges already sit on the speech, so I'm not proposing any changes."
    fake = FakeProvider([Reply(said, [], {}), call("propose_edit", summary=FLOW, ops=MOVE)])
    turn = run(fake, EDIT)
    assert len(fake.requests) == 2  # the nudge was sent
    assert shown(turn) == [("proposal", FLOW)]
    assert "not proposing" not in turn.record()["reply"]


def test_the_answer_field_still_shows_after_a_nudged_text() -> None:
    script = [
        Reply("Here is what I found.", [], {}),
        call("propose_edit", summary=FLOW, answer=ANSWER, ops=MOVE),
    ]
    assert shown(run(FakeProvider(script), ASK)) == [("reply", ANSWER), ("proposal", FLOW)]


def test_a_nudged_text_is_hidden_above_a_proposal_code_falls_back_to() -> None:
    """The earlier proposal was sent back for its length; the model then answers in text twice
    ("I cannot reach it"): code shows the earlier proposal, filled, without that text."""
    add = call("propose_edit", summary="Add the laugh", ops=[{"op": "add", "id": "m1"}])
    text = Reply("I cannot reach it.", [], {"role": "assistant", "content": "I cannot reach it."})
    turn = run(FakeProvider([add, text, text]), "make it 60 s")
    assert turn.status == "done", turn.error
    assert [k for k, _ in shown(turn)] == ["proposal"]
    assert "I cannot reach it" not in turn.record()["reply"]


def test_a_nudged_text_is_hidden_above_a_fill_code_builds() -> None:
    script = [Reply("I cannot reach it.", [], {})] + [
        call("find_moments", query=f"laugh {i}") for i in range(session.MAX_ROUNDS + 1)
    ]
    turn = run(FakeProvider(script), "make it 60 s")
    assert turn.status == "done", turn.error
    kinds = [k for k, _ in shown(turn)]
    assert kinds[-1] == "proposal" and "reply" not in kinds


def test_a_text_reply_is_not_shown_above_the_fill_code_builds_after_it() -> None:
    """The model answers an edit in text twice ("I cannot reach it"); code builds its own card
    (the fill): only the card, and neither the record nor the page's news has the text."""
    said = Reply("I cannot reach it.", [], {"role": "assistant", "content": "I cannot reach it."})
    turn = run(FakeProvider([said, said]), "make it 60 s")
    assert turn.status == "done", turn.error
    events = [e for e in turn.events if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["proposal"] and events[0]["auto"]
    assert "cannot reach" not in turn.record()["reply"]


def test_a_text_reply_without_a_card_is_shown_as_before() -> None:
    """The sequence (24 s) already has the length asked: no card, so the text is the reply."""
    said = Reply("It is 24 s already.", [], {"role": "assistant", "content": "It is 24 s already."})
    turn = run(FakeProvider([said, said]), "make it 24 s")
    assert turn.status == "done", turn.error
    assert shown(turn) == [("reply", "It is 24 s already.")]
    assert turn.record()["reply"] == "It is 24 s already."


# -- a question needs its answer: asked for once (#1713) ----------------------------------------

QUESTION = "is there a jump in m2? and reorder it so it flows better?"


def test_a_question_without_an_answer_is_sent_back_once() -> None:
    script = [
        call("propose_edit", summary=FLOW, ops=MOVE),
        call("propose_edit", summary=FLOW, answer=ANSWER, ops=MOVE),
    ]
    fake = FakeProvider(script)
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 2
    assert "`answer` field" in json.dumps(fake.requests[1]["messages"])
    assert shown(turn) == [("reply", ANSWER), ("proposal", FLOW)]


def test_a_second_empty_answer_is_accepted_without_a_line() -> None:
    fake = FakeProvider([call("propose_edit", summary=FLOW, answer="  ", ops=MOVE)] * 3)
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 3  # one send-back, then accepted, then the answer round
    assert shown(turn) == [("proposal", FLOW)]  # the model's third call (a tool call) is dropped


def test_a_non_question_without_an_answer_is_not_sent_back() -> None:
    fake = FakeProvider([call("propose_edit", summary=FLOW, ops=MOVE)])
    turn = run(fake, EDIT)
    assert len(fake.requests) == 1
    assert shown(turn) == [("proposal", FLOW)]


def test_a_question_with_an_answer_is_not_sent_back() -> None:
    fake = FakeProvider([call("propose_edit", summary=FLOW, answer=ANSWER, ops=MOVE)])
    turn = run(fake, QUESTION)
    assert len(fake.requests) == 1
    assert shown(turn) == [("reply", ANSWER), ("proposal", FLOW)]


def test_the_answer_is_not_asked_in_the_round_of_a_length_send_back() -> None:
    """A proposal short of the length asked goes back for it alone; the answer is asked in a
    later round, never as a second note of the same one."""
    add = [{"op": "add", "id": "m1"}]
    fake = FakeProvider([call("propose_edit", summary="Add the laugh", ops=add)] * 6)
    run(fake, "can you make it 60 s?")
    sent = [json.dumps(r["messages"][-1]) for r in fake.requests[1:]]
    assert sent and "`answer` field" not in sent[0]


def test_a_question_followed_by_an_edit_is_sent_back() -> None:
    fake = FakeProvider([call("propose_edit", summary=FLOW, ops=MOVE)] * 2)
    run(fake, ASK)
    assert len(fake.requests) == 3  # the send-back, then the answer round


@pytest.mark.parametrize("text", ["can you trim the intro?", "add the laugh, ok?"])
def test_a_polite_request_is_not_a_question(text: str) -> None:
    fake = FakeProvider([call("propose_edit", summary=FLOW, ops=MOVE)])
    run(fake, text)
    assert len(fake.requests) == 1


def _text(text: str, json_mode: bool) -> Reply:
    if json_mode:
        return Reply(json.dumps({"tool": "reply", "text": text}))
    return Reply(text, [], {"role": "assistant", "content": text})


REJECTED = call("propose_edit", summary="Moved m99.", ops=[{"op": "move", "id": "m99", "to": 1}])
NUDGED = _text("Now let me search for the jump first.", False)
ASKED = "It jumps at 0:03."  # the answer round's reply


@pytest.mark.parametrize(
    ("json_mode", "before", "after", "text", "requests", "answer"),
    [
        (False, [], [], "Yes, m2 jumps.", 2, "Yes, m2 jumps."),  # the text: no more requests
        (True, [], [], "Yes, m2 jumps.", 2, "Yes, m2 jumps."),
        (False, [], [], "None", 3, ASKED),  # a placeholder: the answer round asks
        # a text after a rejected proposal is about that one, not the answer: the round asks
        (False, [], [REJECTED], "I can't move that clip.", 4, ASKED),
        (False, [NUDGED], [], "", 4, ASKED),  # an empty reply: the nudged text is no answer
        # strict: a text after a read tool is not taken as the answer either
        (False, [], [call("find_moments", query="jump")], "Yes, m2 jumps.", 4, ASKED),
        # a text the nudge answers, then a text: the nudge ended the send-back's turn of asking
        (
            False,
            [],
            [_text("Let me search for the jump first.", False)],
            "Yes, m2 jumps.",
            4,
            ASKED,
        ),
        # the send-back in the round before the closing note: the note is what the text answers
        (
            False,
            [call("find_moments", query=f"q{i}") for i in range(session.MAX_ROUNDS - 2)],
            [],
            "Yes, m2 jumps.",
            session.MAX_ROUNDS + 1,
            ASKED,
        ),
        (True, [], [Reply("{not json")], "Yes, m2 jumps.", 4, ASKED),  # an error was sent back
        # an empty JSON reply is bad JSON: never the empty-answer case, the error is sent back
        (True, [], [Reply("")], "Yes, m2 jumps.", 4, ASKED),
    ],
)
def test_the_sent_back_proposal_is_shown_when_the_model_then_answers_in_text(
    json_mode: bool, before: list[Reply], after: list[Reply], text: str, requests: int, answer: str
) -> None:
    """Bug: a model sent back for the answer that then answered in text got the proposal shown
    with no answer and no answer round. Only its text right after the send-back is shown, after
    the card, never above it (#1713); with no usable text the answer round asks for it."""
    propose = as_json if json_mode else call
    proposed = propose("propose_edit", summary=FLOW, ops=MOVE)
    script = [*before, proposed, *after, _text(text, json_mode), _text(ASKED, json_mode)]
    caps = Capabilities(False, True) if json_mode else Capabilities(True, False)
    fake = FakeProvider(script, caps)
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW), ("reply", answer)]
    assert len(fake.requests) == requests
    assert turn.record()["reply"] == f"Proposed: {FLOW} (changes: 1 moved)\n{answer}"


EMPTY = Reply("", [], {"role": "assistant", "content": ""})


def test_an_empty_reply_after_the_send_back_still_shows_the_proposal() -> None:
    """Bug: a model sent back for the answer that then replied with nothing (no call, no text)
    failed the turn with an empty-answer error, and its valid proposal was never shown."""
    fake = FakeProvider([PROPOSE, EMPTY, _text(ASKED, False)])
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW), ("reply", ASKED)]  # the answer round's reply
    assert len(fake.requests) == 3  # the proposal, the empty reply, the answer round


def test_an_empty_reply_with_no_proposal_held_is_still_an_error() -> None:
    turn = run(FakeProvider([EMPTY]), QUESTION)
    assert turn.status == "failed" and "empty answer" in (turn.error or "")


def test_an_empty_reply_in_the_closing_round_with_a_proposal_held_is_asked_once_more() -> None:
    """Not the new case: the closing round asks once more, then the held proposal is shown."""
    script = [call("find_moments", query=f"jump {i}") for i in range(session.MAX_ROUNDS - 2)]
    fake = FakeProvider([*script, PROPOSE, EMPTY, EMPTY, _text(ASKED, False)])
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW), ("reply", ASKED)]
    assert len(fake.requests) == session.MAX_ROUNDS + 2


def test_a_text_after_the_tools_were_rebuilt_is_not_the_answer_to_the_send_back() -> None:
    """The server refuses tools after the send-back and the turn goes on in JSON mode: the
    conversation is built again, so the text that follows does not answer the send-back."""

    def refuses(messages: Any) -> Reply:
        raise providers.ToolsUnsupportedError("no tools")

    script = [
        call("propose_edit", summary=FLOW, ops=MOVE),
        refuses,
        _text("Yes, m2 jumps.", True),
        _text(ASKED, True),
    ]
    fake = FakeProvider(script, Capabilities(True, False))
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW), ("reply", ASKED)]
    assert len(fake.requests) == 4


def test_an_empty_answer_in_the_closing_round_is_accepted_at_once() -> None:
    script = [call("find_moments", query=f"jump {i}") for i in range(session.MAX_ROUNDS - 1)]
    script.append(call("propose_edit", summary=FLOW, ops=MOVE))
    fake = FakeProvider(script)
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == session.MAX_ROUNDS
    assert shown(turn) == [("proposal", FLOW)]


def test_a_card_code_fills_is_not_sent_back_for_an_answer() -> None:
    fake = FakeProvider(
        [call("propose_edit", summary="Add the laugh", ops=[{"op": "add", "id": "m1"}])] * 3
    )
    turn = run(fake, "is there a laugh? make it 60 s")
    assert not any("`answer` field" in json.dumps(r["messages"]) for r in fake.requests)
    assert turn.status == "done", turn.error


@pytest.mark.parametrize("text", ["None", "null", "N/A", "n/a.", "-", "none."])
def test_a_placeholder_answer_shows_nothing(text: str) -> None:
    turn = run(FakeProvider([call("propose_edit", summary=FLOW, answer=text, ops=MOVE)]), EDIT)
    assert shown(turn) == [("proposal", FLOW)]


def test_a_placeholder_answer_on_a_question_is_sent_back_once_then_shown() -> None:
    fake = FakeProvider([call("propose_edit", summary=FLOW, answer="None", ops=MOVE)] * 3)
    turn = run(fake, QUESTION)
    assert len(fake.requests) == 2
    assert shown(turn) == [("reply", "None"), ("proposal", FLOW)]  # the second one is the answer


def test_a_short_real_answer_is_not_a_placeholder() -> None:
    turn = run(FakeProvider([call("propose_edit", summary=FLOW, answer="No.", ops=MOVE)]), QUESTION)
    assert shown(turn) == [("reply", "No."), ("proposal", FLOW)]


# -- the answer round: one more request when the answer is still missing ---------------------------

PROPOSE = call("propose_edit", summary=FLOW, ops=MOVE)
SAID = Reply("Yes, m2 jumps.", [], {"role": "assistant", "content": "Yes, m2 jumps."})


def _raises(messages: Any) -> Reply:
    raise providers.ProviderError("the model stopped")


def test_the_answer_round_asks_once_for_the_answer_alone_and_shows_it_after_the_proposal() -> None:
    fake = FakeProvider([PROPOSE, PROPOSE, SAID])
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 3  # the model's two proposals, then the answer round
    assert shown(turn) == [("proposal", FLOW), ("reply", "Yes, m2 jumps.")]
    last = fake.requests[2]
    assert [t["function"]["name"] for t in last["tools"]] == ["propose_edit"]
    ask = last["messages"][-1]["content"]
    assert QUESTION in ask and "one sentence" in ask
    assert last["messages"][-2]["role"] == "tool"  # the proposal's call has its result
    assert turn.record()["reply"] == f"Proposed: {FLOW} (changes: 1 moved)\nYes, m2 jumps."


def test_the_answer_round_in_json_mode_takes_only_a_reply() -> None:
    fake = FakeProvider(
        [
            as_json("propose_edit", summary=FLOW, ops=MOVE),
            as_json("propose_edit", summary=FLOW, ops=MOVE),
            Reply(json.dumps({"tool": "reply", "text": "Yes, m2 jumps."})),
        ],
        Capabilities(False, True),
    )
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("proposal", FLOW), ("reply", "Yes, m2 jumps.")]
    assert fake.requests[2]["schema"]["properties"]["tool"]["enum"] == ["reply"]
    assert fake.requests[2]["tools"] is None


ROUND = {
    "empty": Reply("", [], {"role": "assistant", "content": ""}),
    "a placeholder": Reply("None", [], {"role": "assistant", "content": "None"}),
    # other ops: run, it would add a second proposal
    "a tool call": call(
        "propose_edit", summary="Other.", ops=[{"op": "move", "id": "m2", "to": 1}]
    ),
    "an error": _raises,
}


@pytest.mark.parametrize("what", list(ROUND))
def test_an_answer_round_without_a_text_answer_ends_the_turn_as_before(what: str) -> None:
    fake = FakeProvider([PROPOSE, PROPOSE, ROUND[what], SAID])
    turn = run(fake, QUESTION)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 3  # never asked again
    assert [e["kind"] for e in turn.events] == ["proposal"]


def test_an_answer_round_never_runs_with_an_answer_or_without_a_question() -> None:
    for script, text, wanted in (
        ([call("propose_edit", summary=FLOW, answer=ANSWER, ops=MOVE), SAID], QUESTION, 1),
        ([PROPOSE, call("propose_edit", summary=FLOW, answer=ANSWER, ops=MOVE), SAID], QUESTION, 2),
        ([PROPOSE, SAID], EDIT, 1),
    ):
        fake = FakeProvider(script)
        run(fake, text)
        assert len(fake.requests) == wanted, text


def test_the_answer_round_follows_a_card_code_builds_in_the_place_of_the_models() -> None:
    """The minutes given as "seconds": 0.25 are code's 15 s; the model had no answer when asked
    once, so the card code built is shown and the answer round runs after it."""
    text = "is there a jump in the intro? and trim 0.25 minutes"
    minutes = call("propose_edit", summary="Trimmed", ops=[{"op": "shorten", "seconds": 0.25}])
    fake = FakeProvider([PROPOSE, minutes, SAID])
    turn = run(fake, text)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 3  # the model's two proposals, then the answer round
    assert [k for k, _ in shown(turn)] == ["proposal", "reply"]
    proposal, reply = shown(turn)
    assert proposal[1].startswith("Shortened by 15 s as you asked")  # code's, not the model's
    assert reply == ("reply", "Yes, m2 jumps.")
    assert "one sentence" in fake.requests[2]["messages"][-1]["content"]


def test_cancelling_during_the_answer_round_leaves_the_proposal_shown() -> None:
    held: list[session.Turn] = []

    def cancel(messages: Any) -> Reply:
        held[0].cancel()
        return SAID

    turn = session.Turn(FakeProvider([PROPOSE, PROPOSE, cancel]), project(), QUESTION)
    held.append(turn)
    turn.start()
    assert turn.done.wait(10)
    assert turn.status == "cancelled"
    assert shown(turn) == [("proposal", FLOW)]
    assert turn.proposal(turn.events[-1]["id"]) is not None  # still usable
