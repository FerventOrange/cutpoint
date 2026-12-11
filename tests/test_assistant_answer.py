"""The answer to a question asked with an edit (#1713): the text a model writes next to its tool
calls (the latest round's that has some) and propose_edit's ``answer`` are shown as a reply line
before the proposal, never cut and never checked for claims, and kept in the turn's record; an
earlier turn's proposal that was not applied says so to later turns.

The model is a :class:`FakeProvider`; the Anthropic adapter runs over the ``Wire`` stub. Every
message and moment is invented.
"""

from __future__ import annotations

import dataclasses
import json
import time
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
from cutpoint.assistant import intent, ops, session
from cutpoint.assistant.proposing import MAX_SUMMARY
from cutpoint.assistant.providers import AnthropicProvider, Capabilities, Reply, ToolCall
from cutpoint.assistant.session import _answer_text

ASK = "do any clips have a jump in them? and reorder it so it flows better"
ANSWER = "Yes: m2 is a jump."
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


# -- the reply shapes of the issue's repro ------------------------------------------------------

SHAPES = {
    "beside the proposal": [beside(ANSWER, ("propose_edit", {"summary": FLOW, "ops": MOVE}))],
    "beside an earlier lookup": [
        beside(f"{ANSWER} Let me check the others.", ("find_moments", {"query": "jump"})),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ],
    "the answer field": [call("propose_edit", summary=FLOW, answer=ANSWER, ops=MOVE)],
}


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_answer_is_a_reply_line_before_the_proposal_and_in_the_record(shape: str) -> None:
    turn = run(FakeProvider(SHAPES[shape]), ASK)
    assert turn.status == "done", turn.error
    # "Let me check the others." only announces a lookup: not part of the line
    assert shown(turn) == [("reply", ANSWER), ("proposal", FLOW)]
    assert turn.record()["reply"] == f"{ANSWER}\nProposed: {FLOW} (changes: 1 moved)"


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


# -- never cut, never checked; the summary is cut first -----------------------------------------


def test_a_long_answer_is_never_cut_and_the_summary_is() -> None:
    answer = "Yes. " + "m2 has a jump near its end and it lands cleanly. " * 20
    summary = "Reordered so it flows better: " + "the opening builds and the end lands, " * 20
    turn = run(FakeProvider([call("propose_edit", summary=summary, answer=answer, ops=MOVE)]), ASK)
    (reply, proposal) = shown(turn)
    assert reply == ("reply", answer.strip())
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


def test_text_beside_the_calls_is_not_checked_for_claims() -> None:
    said = "Nothing was removed; m2 is a jump."
    turn = run(FakeProvider([beside(said, ("propose_edit", {"summary": FLOW, "ops": MOVE}))]), ASK)
    assert shown(turn) == [("reply", said), ("proposal", FLOW)]


# -- which text: the final round's, else an earlier one's ---------------------------------------


def test_the_final_rounds_text_wins_over_an_earlier_one() -> None:
    script = [
        beside("First look.", ("find_moments", {"query": "jump"})),
        beside(ANSWER, ("propose_edit", {"summary": FLOW, "ops": MOVE})),
    ]
    assert shown(run(FakeProvider(script), ASK))[0] == ("reply", ANSWER)


def test_without_text_in_the_final_round_the_latest_earlier_text_is_the_line() -> None:
    script = [
        beside("First look.", ("find_moments", {"query": "jump"})),
        beside(ANSWER, ("find_moments", {"query": "landing"})),
        call("find_moments", query="air"),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ]
    assert shown(run(FakeProvider(script), ASK)) == [("reply", ANSWER), ("proposal", FLOW)]


def test_the_answer_field_wins_over_the_text_beside_the_calls() -> None:
    script = [
        beside("Here it is.", ("propose_edit", {"summary": FLOW, "answer": ANSWER, "ops": MOVE}))
    ]
    assert shown(run(FakeProvider(script), ASK)) == [("reply", ANSWER), ("proposal", FLOW)]


def test_the_answer_of_a_rejected_proposal_goes_with_the_next_one() -> None:
    script = [
        call("propose_edit", summary=FLOW, answer=ANSWER, ops=[{"op": "add", "id": "m99"}]),
        call("propose_edit", summary="", answer="ignored, no summary", ops=MOVE),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ]
    turn = run(FakeProvider(script), ASK)
    assert turn.status == "done", turn.error
    # an empty summary is still refused; its answer is the latest one
    assert shown(turn) == [("reply", "ignored, no summary"), ("proposal", FLOW)]


def test_a_plain_proposal_without_any_text_gets_no_reply_line() -> None:
    turn = run(FakeProvider([call("propose_edit", summary=FLOW, ops=MOVE)]), ASK)
    assert shown(turn) == [("proposal", FLOW)]
    assert turn.record()["reply"] == f"Proposed: {FLOW} (changes: 1 moved)"


def test_a_long_lookup_with_a_counts_only_summary_keeps_the_answer() -> None:
    """The shape seen with a hosted model (#1713): many transcript lookups, the answer written
    next to the first of them, then a proposal whose summary is only counts."""
    counts = "Changes: 1 moved; 24 s in all."
    lookups = [("get_transcript", {"id": f"m{i}"}) for i in (1, 2, 3)]
    script = [
        beside(ANSWER, *lookups),
        call("get_transcript", id="m1"),
        call("get_transcript", id="m2"),
        call("propose_edit", summary=counts, ops=MOVE),
    ]
    turn = run(FakeProvider(script), ASK)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("reply", ANSWER), ("proposal", counts)]
    assert turn.record()["reply"] == f"{ANSWER}\nProposed: {counts}"  # its counts once


def test_anthropic_text_before_tool_use_is_the_reply_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    edit = {"summary": FLOW, "ops": MOVE}
    Wire(
        monkeypatch,
        _Resp({"id": "claude-x"}),
        an_reply({"type": "text", "text": ANSWER}, tool_use("tu1", "propose_edit", **edit)),
    )
    turn = session.Turn(AnthropicProvider("", "", 0, KEY), project(), ASK)
    turn.start()
    assert turn.done.wait(10)
    assert turn.status == "done", turn.error
    assert shown(turn) == [("reply", ANSWER), ("proposal", FLOW)]


@pytest.mark.parametrize(
    "said",
    [
        "Let me check m5's transcript.",
        "Now let me search for the jumps. I'll check m2 first.",
        "OK, I'll propose the new order.\nLet me look at the landing.",
    ],
)
def test_text_that_only_announces_lookups_gives_no_reply_line(said: str) -> None:
    script = [
        beside(said, ("find_moments", {"query": "jump"})),
        beside(said, ("propose_edit", {"summary": FLOW, "ops": MOVE})),
    ]
    turn = run(FakeProvider(script), ASK)
    assert shown(turn) == [("proposal", FLOW)]
    assert turn.record()["reply"] == f"Proposed: {FLOW} (changes: 1 moved)"


def test_an_announcement_in_the_final_round_leaves_the_earlier_answer() -> None:
    script = [
        beside(f"{ANSWER} Let me look at the rest.", ("find_moments", {"query": "jump"})),
        beside("I'll propose the new order now.", ("propose_edit", {"summary": FLOW, "ops": MOVE})),
    ]
    assert shown(run(FakeProvider(script), ASK)) == [("reply", ANSWER), ("proposal", FLOW)]


def test_answer_sentences_around_an_announcement_are_kept_in_order() -> None:
    said = "Yes, two clips have a jump! Let me check m5 too. They are m2 and m3."
    script = [beside(said, ("propose_edit", {"summary": FLOW, "ops": MOVE}))]
    line = "Yes, two clips have a jump! They are m2 and m3."
    assert shown(run(FakeProvider(script), ASK)) == [("reply", line), ("proposal", FLOW)]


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
    saved = run(FakeProvider([call("propose_edit", **edit)]), ASK).record()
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


# -- review cycle 1: lines, a colon, narration, ranges, the nudged reply -------------------------


def test_a_list_keeps_its_lines() -> None:
    said = "Two have a jump:\n- m2 (jump)\n- m5 (drop)\nLet me check the rest."
    assert _answer_text(said) == "Two have a jump:\n- m2 (jump)\n- m5 (drop)"


def test_an_announcement_after_a_colon_keeps_the_answer_before_it() -> None:
    assert _answer_text("Yes, m2 has a jump: let me check the others.") == "Yes, m2 has a jump"


@pytest.mark.parametrize(
    "said",
    [
        "Searching for jumps.",
        "Checking m5.",
        "Looking at the transcript\u2026",
        "Reading m3's lines.",
        "Finding the quiet parts.",
        "Now checking the landing...",
        "OK, scanning m4.",
        "Going through m1 to m4 now.",
        "Pulling up the transcript of m2.",
        "Analysing the pacing.",
    ],
)
def test_a_sentence_that_only_narrates_a_lookup_is_left_out(said: str) -> None:
    assert _answer_text(said) == ""
    assert _answer_text(f"{said} {ANSWER}") == ANSWER


@pytest.mark.parametrize(
    "said",
    [
        "Cutting m2 leaves 58 s.",
        "Nothing in m5 is funny.",
        "Checking m5 shows a jump.",
        "Looking at m5, it has a jump.",
        "Reviewing the clips: m2 is the best.",
        "Searching found no jumps.",
        "Searching gave nothing.",
        "Checking m2 revealed a jump.",
        "Searching for jumps turned up nothing.",
        "Searching m1-m4 returned two jumps.",
        "Checking m2 and m5 confirmed jumps.",
        "Looking at m5 it jumps twice.",
        "Reading m3 \u2014 no laugh there.",
        "Searching for the jumps in m2 and m5 I see one in m2.",
    ],
)
def test_an_answer_that_starts_like_narration_is_kept(said: str) -> None:
    assert _answer_text(said) == said


def test_a_long_run_of_spaces_is_read_in_linear_time() -> None:
    """A sentence that starts like narration and fails late, after 200k spaces, is not matched
    again from every space (it was quadratic: minutes)."""
    said = "Searching" + " " * 200_000 + ", it has a jump."
    began = time.perf_counter()
    assert _answer_text(said) == said
    assert time.perf_counter() - began < 2.0


def test_narration_beside_the_calls_gives_no_reply_line() -> None:
    script = [
        beside("Searching for jumps.", ("find_moments", {"query": "jump"})),
        beside("Checking m2.", ("propose_edit", {"summary": FLOW, "ops": MOVE})),
    ]
    assert shown(run(FakeProvider(script), ASK)) == [("proposal", FLOW)]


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


def test_a_nudged_text_answer_is_the_reply_line_of_the_proposal_after_it() -> None:
    script = [
        Reply(f"{ANSWER} Let me look further.", [], {}),  # an edit asked for in text: nudged
        call("propose_edit", summary=FLOW, ops=MOVE),
    ]
    fake = FakeProvider(script)
    turn = run(fake, ASK)
    assert len(fake.requests) == 2  # the nudge was sent
    assert shown(turn) == [("reply", ANSWER), ("proposal", FLOW)]


def test_the_answer_field_wins_over_a_nudged_text_answer() -> None:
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


def test_a_nudged_text_shows_above_the_models_own_proposal_after_it() -> None:
    script = [
        Reply("Two clips have a laugh: m1 and m3.", [], {}),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ]
    turn = run(FakeProvider(script), "make it flow better")
    assert shown(turn) == [("reply", "Two clips have a laugh: m1 and m3."), ("proposal", FLOW)]


def test_a_nudged_text_is_hidden_above_the_models_own_proposal_code_tops_up() -> None:
    """The model answers in text (nudged), then proposes the same short sequence until it is
    taken: code tops it up to the length asked, so the text, about the proposal before the
    top-up, is not shown above it."""
    said = "Two clips have a laugh: m1 and m3."
    add = call("propose_edit", summary="Add the laugh", ops=[{"op": "add", "id": "m1"}])
    turn = run(FakeProvider([Reply(said, [], {}), *[add] * 4]), "build about 4 minutes")
    assert turn.status == "done", turn.error
    events = [e for e in turn.events if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["proposal"] and events[0]["auto"]
    assert said not in turn.record()["reply"]


def test_a_nudged_text_is_hidden_above_an_earlier_proposal_code_swaps_in() -> None:
    """The model answers in text (nudged), proposes 10 s of the 60 s asked three times (sent
    back), then a worse 4 s: code shows the closest, the 10 s one (nothing to fill it with), and
    not the text, said before the proposal it shows."""
    said = "Two clips have a laugh: m1 and m3."
    laugh = {"id": "k1", "source": A, "start": 0.0, "end": 10.0, "label": "laugh"}
    proj = session.Project([laugh], [], ops.Durations({A: 10.0}, lambda _p: None), "", "key0")
    whole = call("propose_edit", summary="Add the laugh", ops=[{"op": "add", "id": "m1"}])
    part = call(
        "propose_edit",
        summary="Add part of the laugh",
        ops=[{"op": "add", "id": "m1", "start": 2.0, "end": 6.0}],
    )
    script = [Reply(said, [], {}), whole, whole, whole, part]
    turn = run(FakeProvider(script), "make it 60 s", proj=proj)
    assert turn.status == "done", turn.error
    events = [e for e in turn.events if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["proposal"]
    assert events[0]["summary"].startswith("Add the laugh") and not events[0].get("auto")


class _Mixes:
    """An intent reader that reads every message as asking to mix kinds."""

    def read(self, text: str, cancelled: Any = None) -> intent.Intent:
        return dataclasses.replace(intent.Intent.from_regex(text), mix=True)


def test_a_nudged_text_is_hidden_above_the_models_own_proposal_code_spreads() -> None:
    """The model answers in text (nudged), then builds 6 action clips and 3 laughs in a row: code
    spreads the laughs between them, so the text is not shown above the spread proposal."""
    labels = ["fast"] * 6 + ["laugh"] * 3
    cands = [
        {"id": f"k{i}", "source": A, "start": 10.0 * i, "end": 10.0 * i + 10, "label": label}
        for i, label in enumerate(labels)
    ]
    proj = session.Project(cands, [], ops.Durations({A: 1000.0}, lambda _p: None), "", "key0")
    said = "Three clips have a laugh: m7, m8 and m9."
    build = call(
        "propose_edit",
        summary="Build the sequence",
        ops=[{"op": "add", "id": f"m{i + 1}"} for i in range(len(cands))],
    )
    fake = FakeProvider([Reply(said, [], {}), build])
    turn = session.Turn(fake, proj, "break up the action with the funny moments", reader=_Mixes())
    turn.start()
    assert turn.done.wait(10)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 2  # the nudge was sent
    events = [e for e in turn.events if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["proposal"]
    assert events[0]["pace"]["moved"] and not events[0].get("auto")


def test_side_text_after_a_nudge_is_the_later_answer() -> None:
    script = [
        Reply(ANSWER, [], {}),  # nudged
        beside("Two have a jump: m2 and m5.", ("find_moments", {"query": "jump"})),
        call("propose_edit", summary=FLOW, ops=MOVE),
    ]
    line = "Two have a jump: m2 and m5."
    assert shown(run(FakeProvider(script), ASK)) == [("reply", line), ("proposal", FLOW)]
