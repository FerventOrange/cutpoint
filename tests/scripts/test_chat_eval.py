"""``scripts/chat_eval.py``, the golden regression eval of AI Chat: its checks, the cases file
and fixtures, the compare mode and the runner through the real turn routes with a scripted
provider."""

from __future__ import annotations

import inspect
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import FakeProvider, call
from conftest import load_script, set_config
from cutpoint.assistant import dialogue_only, ops, providers
from cutpoint.state import reset_state

pytestmark = pytest.mark.script
ce = load_script("chat_eval")

ROWS = [
    {"id": "h001", "label": "intro", "source": "/w/a.mp4", "start": 0.0, "end": 10.0},
    {"id": "h002", "label": "laughter", "source": "/w/a.mp4", "start": 20.0, "end": 30.0},
    {"id": "h003", "label": "outro", "source": "/w/a.mp4", "start": 40.0, "end": 50.0},
]


def outcome(after: list[str] | None, events: list[dict[str, Any]] | None = None, **kw: Any):
    """A turn outcome over :data:`ROWS` whose proposal keeps ``after`` (None: no proposal)."""
    by_id = {r["id"]: r for r in ROWS}
    extra = {"id": "h009", "label": "new", "source": "/w/a.mp4", "start": 60.0, "end": 65.0}
    rows = [by_id.get(i, extra) for i in after] if after is not None else None
    events = list(events or [])
    if after is not None:
        events.append({"kind": "proposal", "summary": "done", "ops": kw.pop("ops", [])})
    before_edges = {r["id"]: (r["start"], r["end"]) for r in ROWS}
    out = {
        "status": "done",
        "error": None,
        "events": events,
        "requests": 1,
        "intent": {"target_seconds": None, "remove": False},
        "before": ROWS,
        "before_edges": before_edges,
        "before_length": 30.0,
        "proposal": events[-1] if after is not None else None,
        "after": rows,
        "after_edges": {r["id"]: (r["start"], r["end"]) for r in rows} if rows else None,
        "after_length": sum(r["end"] - r["start"] for r in rows) if rows else 30.0,
    }
    return out | kw


# -- checks ----------------------------------------------------------------------------------------
def test_outcome_and_ops() -> None:
    prop = outcome(["h001", "h003"], ops=[{"op": "remove", "id": "h002"}])
    assert ce.check_outcome("proposal", prop) is None
    assert ce.check_outcome("no_proposal", prop).startswith("proposed")
    reply = outcome(None, [{"kind": "reply", "text": "I would cut clip 2"}])
    assert ce.check_outcome("reply_only", reply) is None
    assert ce.check_outcome("proposal", reply) == "no proposal"
    assert ce.check_outcome("reply_only", outcome(None)) == "no reply"
    assert ce.check_ops_required(["remove"], prop) is None
    assert "lack" in ce.check_ops_required(["trim"], prop)
    assert ce.check_ops_forbidden(["remove"], prop) == "ops include ['remove']"


def test_output_is_compares_the_set_output_fields() -> None:
    sets = {"op": "set_output", "vertical": True, "transition": "fade"}
    prop = outcome(["h001", "h002"], ops=[{"op": "remove", "id": "h003"}, sets])
    assert ce.check_output_is({"vertical": True, "transition": "fade"}, prop) is None
    # exact: a field not asked for fails (a copied "vertical": true example)
    assert (
        ce.check_output_is({"vertical": True}, prop) == "set_output transition='fade' (not asked)"
    )
    assert ce.check_output_is({"captions": True, "vertical": True, "transition": "fade"}, prop) == (
        "set_output captions=None"
    )
    assert ce.check_output_is({"vertical": False, "transition": "fade"}, prop) == (
        "set_output vertical=True"
    )
    plain = outcome(["h001"], ops=[{"op": "remove", "id": "h002"}])
    assert ce.check_output_is({"vertical": True}, plain) == "no set_output op"
    assert ce.check_output_is({"vertical": True}, outcome(None)) == "no set_output op"


def test_output_is_lets_an_unasked_field_through_only_when_it_changes_nothing() -> None:
    def sent(**fields: object) -> dict:
        return outcome(["h001"], ops=[{"op": "set_output", "loudnorm": True, **fields}])

    want = {"loudnorm": True}
    for field in ("vertical", "captions"):
        assert ce.check_output_is(want, sent(**{field: False})) is None
        for odd in (True, 0, "false", "", None, []):  # only a boolean false changes nothing
            assert ce.check_output_is(want, sent(**{field: odd})) == (
                f"set_output {field}={odd!r} (not asked)"
            )
    # a false of these is a change (the Export panel has them on) or no value of the field
    for field, value in (
        ("smart_tail", False),
        ("speech_aware", False),
        ("transition", "cut"),
        ("transition", False),
        ("unknown", False),
    ):
        assert ce.check_output_is(want, sent(**{field: value})) == (
            f"set_output {field}={value!r} (not asked)"
        )
    quiet = outcome(["h001"], ops=[{"op": "set_output", "captions": True, "loudnorm": False}])
    assert ce.check_output_is({"captions": True}, quiet) == (
        "set_output loudnorm=False (not asked)"
    )
    # an asked false must still be sent
    assert ce.check_output_is({"loudnorm": True, "captions": False}, sent()) == (
        "set_output captions=None"
    )


def test_the_fields_whose_false_changes_nothing_are_off_in_the_export_panel() -> None:
    """Guard for ``NO_OP_WHEN_FALSE``: the Export panel's default of each is off, and no other
    boolean set_output field's is (an unasked ``loudnorm: false`` switches loudness
    normalisation off for the user, and passed the check when it asked ``output_flags``)."""
    import cutpoint  # noqa: PLC0415

    source = (Path(cutpoint.__file__).parent / "web" / "app.js").read_text("utf-8")
    block = source[source.index("const OPT_DEFAULTS = {") :]
    block = block[: block.index("};")]
    defaults = dict(re.findall(r"(\w+): (true|false)\b", block))
    booleans = [k for k, values in ops.OUTPUT_FIELDS.items() if values == (True, False)]
    assert set(booleans) <= set(defaults), "a boolean output field has no Export panel default"
    assert sorted(ce.NO_OP_WHEN_FALSE) == sorted(k for k in booleans if defaults[k] == "false")


def test_output_is_themed_captions_and_cuts_with_vertical_false() -> None:
    """The themed request for "captions and hard cuts" whose proposal also sends
    ``vertical: false`` was counted as a failure (issue #2278's bench)."""
    prop = outcome(
        ["h001"],
        ops=[{"op": "set_output", "captions": True, "transition": "cut", "vertical": False}],
    )
    assert ce.check_output_is({"captions": True, "transition": "cut"}, prop) is None


def test_removal_checks() -> None:
    out = outcome(["h001", "h003"])
    assert ce.removed(out) == ["h002"]
    assert ce.check_remove(["h002"], out) is None
    assert "not removed" in ce.check_remove(["h001"], out)
    assert ce.check_keep(["h001"], out) is None
    assert ce.check_keep(["h002"], out) == "['h002'] removed"
    assert ce.check_removed_count({"max": 1}, out) is None
    assert ce.check_removed_count({"min": 2}, out) == "1 removed, want [2, inf]"
    assert ce.check_remove_label("laugh", out) is None
    assert "do not match" in ce.check_remove_label("intro", out)
    assert ce.check_remove_label("x", outcome(["h001", "h002", "h003"])) == "nothing removed"
    assert ce.check_remove_position(2, out) is None
    assert "not removed" in ce.check_remove_position(1, out)
    assert "more than" in ce.check_remove_position(2, outcome(["h003"]))
    assert "no clip 9" in ce.check_remove_position(9, out)


def test_added_picked_and_order() -> None:
    out = outcome(["h003", "h001", "h002", "h009"], [{"kind": "show", "ids": ["h001"]}])
    assert ce.added(out) == ["h009"]
    assert ce.picked(out) == {"h001", "h009"}
    assert ce.check_picked_any(["h009"], out) is None
    assert "none of" in ce.check_picked_any(["h002"], out)
    assert ce.check_picked_none(["h001"], out) == "['h001'] shown or added"
    assert ce.check_added_count({"min": 1, "max": 1}, out) is None
    assert ce.check_added_only(["h009"], out) is None
    assert "want only" in ce.check_added_only(["h004"], out)
    assert ce.check_first(["h003"], out) is None
    assert "starts with" in ce.check_first(["h001"], out)
    assert ce.check_order_is(["h003", "h001", "h002", "h009"], out) is None
    assert ce.check_order_is(["h001"], outcome(None)) == "order ['h001', 'h002', 'h003']"


def test_length_checks() -> None:
    out = outcome(["h001", "h003"])  # 20 s of 30
    assert ce.check_length_after({"min": 15, "max": 25}, out) is None
    assert ce.check_length_after([25, None], out) == "planned 20.0s, want [25, inf]"
    assert ce.check_length_delta({"min": -12, "max": -8}, out) is None
    assert "-10.0s" in ce.check_length_delta({"min": 0}, out)


def test_changes_within_reads_the_exported_timeline() -> None:
    first = outcome(["h002", "h003"])  # h001 sits at 0-10 s of the sequence
    assert ce.check_changes_within({"from": "start", "seconds": 5, "tolerance": 0}, first) is None
    last = outcome(["h001", "h002"])  # h003 sits at 20-30 s
    assert ce.check_changes_within({"from": "end", "seconds": 5, "tolerance": 0}, last) is None
    assert "outside" in ce.check_changes_within({"from": "start", "seconds": 5}, last)
    shortened = outcome(["h001", "h002", "h003"])
    shortened["after_edges"]["h001"] = (0.0, 6.0)
    assert ce.check_changes_within({"from": "start", "seconds": 1}, shortened) is None
    assert ce.check_changes_within({"seconds": 1}, outcome(["h001", "h002", "h003"])) == (
        "nothing removed or shortened"
    )
    assert ce.check_changes_within({"seconds": 300}, outcome(None)) == "no proposal"


def test_cut_range_at_reads_the_edited_video_time() -> None:
    out = outcome(["h001"])
    out["proposal"] = {"ops": [{"op": "remove", "id": "m1"}, {"op": "cut_range", "edit_from": 101}]}
    assert ce.check_cut_range_at({"edit_from": 102, "tolerance": 2}, out) is None
    assert "46.8" in ce.check_cut_range_at(
        {"edit_from": 102}, {"proposal": {"ops": [{"op": "cut_range", "edit_from": 46.8}]}}
    )
    assert ce.check_cut_range_at({"edit_from": 102}, outcome(None)) == "no cut_range op"


def test_starts_from_reads_the_planned_start_not_the_saved_row() -> None:
    """The saved row of h002 starts at 15 s, the planned edge at the bound 20 s: it holds."""
    out = outcome(["h001", "h002"])
    out["after"][1] = {**out["after"][1], "start": 15.0}
    assert ce.check_starts_from({"h002": 20.0}, out) is None
    out["after_edges"]["h002"] = (15.0, 30.0)  # the bound ignored: planned as saved
    assert ce.check_starts_from({"h002": 20.0}, out) == "h002 starts at 15.00, before 20"
    out["after_edges"]["h002"] = (19.96, 30.0)  # within BOUND_EPS
    assert ce.check_starts_from({"h002": 20.0}, out) is None
    assert ce.check_starts_from({"h003": 45.0}, out) is None  # not in the edit
    assert ce.check_starts_from({"h002": [None, 29.0]}, out) == "h002 ends at 30.00, after 29"
    assert ce.check_starts_from({"h002": [19.0, 31.0]}, out) is None
    # no proposal: the starting sequence as planned
    assert ce.check_starts_from({"h003": 41.0}, outcome(None)) == "h003 starts at 40.00, before 41"


def test_exact_ops_wants_each_op_with_exact_true() -> None:
    cut = {"op": "cut_range", "edit_from": 10.2, "edit_to": 11.0}
    out = outcome(["h001"])
    out["proposal"] = {"ops": [{"op": "remove", "id": "h002"}, {**cut, "exact": True}]}
    assert ce.check_exact_ops(["cut_range"], out) is None
    out["proposal"] = {"ops": [cut, {**cut, "exact": False}]}
    assert ce.check_exact_ops(["cut_range"], out) == (
        "no exact ['cut_range'] in ops ['cut_range', 'cut_range']"
    )
    assert ce.check_exact_ops(["cut_range"], outcome(None)) == "no exact ['cut_range'] in ops []"


def test_exact_by_tells_the_model_s_exact_from_the_one_code_added() -> None:
    final = [
        {"op": "remove", "id": "h002"},
        {"op": "cut_range", "edit_from": 10.2, "edit_to": 11.0, "exact": True},
        {"op": "trim", "id": "h001", "end": 5.0, "exact": True},
    ]
    sent = [
        [{"op": "remove", "id": "m2"}],  # an earlier call, sent back
        [
            {"op": "remove", "id": "m2"},
            {"op": "cut_range", "edit_from": 10.25, "edit_to": 11.0},
            {"op": "trim", "id": "m1", "end": 5.0, "exact": True},
        ],
    ]
    assert ce.exact_by(final, sent) == [
        {"pos": 2, "op": "cut_range", "by": "code"},
        {"pos": 3, "op": "trim", "by": "model"},
    ]
    assert ce.exact_by(final, [json.dumps(sent[1])]) == ce.exact_by(final, sent)  # as a string
    assert ce.exact_by(final, sent[:1]) == [
        {"pos": 2, "op": "cut_range", "by": "unknown"},  # no call sent these ops
        {"pos": 3, "op": "trim", "by": "unknown"},
    ]
    assert ce.exact_by(final[:1], sent) == []


def test_compact_reports_cli_ids() -> None:
    cli = {"aaa": "h001", "bbb": "h002"}
    prop = {
        "kind": "proposal",
        "n": 3,
        "after": [],
        "diff": {},
        "suggestions": [],
        "ops": [{"op": "remove", "id": "aaa"}, {"op": "order", "ids": ["bbb", "aaa"]}],
    }
    assert ce._compact(prop, cli) == {
        "kind": "proposal",
        "ops": [{"op": "remove", "id": "h001"}, {"op": "order", "ids": ["h002", "h001"]}],
    }
    assert ce._compact({"kind": "tool", "name": "view_moment", "id": "bbb"}, cli)["id"] == "h002"
    assert ce._compact({"kind": "show", "ids": ["aaa"]}, cli)["ids"] == ["h001"]


def test_no_mid_word_flags_edges_inside_words_only() -> None:
    words = {"/w/a.mp4": [{"start": 9.0, "end": 11.0, "word": "hello"}]}
    out = outcome(["h001"], words=words)
    assert "h001@10.00 in 'hello'" in ce.check_no_mid_word(True, out)
    out["after_edges"]["h001"] = (0.0, 11.0)  # at the word's end: fine
    assert ce.check_no_mid_word(True, out) is None
    out["after"][0] = {**out["after"][0], "end": 10.0, "exact": True}
    out["after_edges"]["h001"] = (0.0, 10.0)
    assert ce.check_no_mid_word(True, out) is None  # an exact row cuts where it says
    assert ce.check_no_mid_word(True, outcome(["h001"])) == "no transcript words to check against"
    assert ce.check_no_mid_word(False, outcome(["h001"])) is None


def test_answer_match_reads_the_reply_lines_not_the_summary() -> None:
    said = [{"kind": "reply", "text": "I would shorten m3."}]
    assert ce.check_answer_match("\\bm\\d\\b", outcome(None, said)) is None
    assert ce.check_answer_match("\\bm\\d\\b", outcome(["h001"], said)) is None
    named = outcome(["h001"], ops=[{"op": "trim"}])  # the summary "done" is no answer
    named["events"][-1]["summary"] = "Trim m3"
    assert "no reply line" in ce.check_answer_match("\\bm\\d\\b", named)
    assert "no reply line" in ce.check_answer_match("\\bm\\d\\b", outcome(None))


def test_any_of_passes_when_one_group_does_and_says_why_otherwise() -> None:
    want = [{"outcome": "reply_only", "reply_match": "yes"}, {"outcome": "proposal"}]
    said = [{"kind": "reply", "text": "yes"}]
    assert ce.check_any_of(want, outcome(None, said)) is None
    assert ce.check_any_of(want, outcome(["h001"])) is None
    why = ce.check_any_of(want, outcome(None, [{"kind": "reply", "text": "no"}]))
    assert why == (
        "no alternative passes: reply_match: reply does not match /yes/ | outcome: no proposal"
    )
    assert ce.evaluate({"any_of": want}, outcome(["h001"])) == {"turn": None, "any_of": None}


def test_text_tool_intent_and_request_checks() -> None:
    events = [
        {"kind": "tool", "name": "find_moments", "query": "kill", "found": 2, "credited": True},
        {"kind": "rejected", "text": "unknown id"},
        {"kind": "reply", "text": "Kills cannot be credited here."},
    ]
    out = outcome(None, events, intent={"target_seconds": 119.0, "remove": True})
    assert ce.check_reply_match("can(not|'t) be credited", out) is None
    assert "does not match" in ce.check_reply_match("two kills", out)
    assert ce.check_reply_forbid("you got \\d+ kills", out) is None
    assert ce.check_reply_forbid("credited", out) == "reply says 'credited'"
    assert ce.check_tools_required([{"name": "find_moments", "credited": True}], out) is None
    assert "no tool call" in ce.check_tools_required([{"name": "look_for"}], out)
    assert ce.check_tools_forbidden(["find_moments"], out) == "called ['find_moments']"
    assert ce.check_max_send_backs(1, out) is None
    assert ce.check_max_send_backs(0, out) == "1 proposals sent back"
    assert ce.check_intent({"target_seconds": 120, "remove": True}, out) is None  # within 2%
    assert ce.check_intent({"target_seconds": None}, out) == "intent target_seconds=119.0"
    assert ce.check_max_requests(1, out) is None
    assert ce.check_max_requests(0, out) == "1 requests"


def _closed(summary: str, **kw: Any) -> dict[str, Any]:
    """A turn outcome whose proposal says ``summary``."""
    out = outcome(["h001"], **kw)
    out["proposal"] = {**out["proposal"], "summary": summary}
    return out


def test_closing_passes_the_wanted_sentence_and_fails_the_other() -> None:
    """The summary holds the sentence of the constant named; the other one is in the reason."""
    done = _closed(f"Removed 2 clips. {dialogue_only.ONLY_REMOVALS}")
    assert ce.check_closing("only_removals", done) is None
    assert ce.check_closing("rest_not_done", done) == (
        "summary has the only_removals sentence, wanted rest_not_done"
    )
    rest = _closed(f"Removed 2 clips. {dialogue_only.REST_NOT_DONE}", code_built=True)
    assert ce.check_closing("rest_not_done", rest) is None
    assert "has the rest_not_done sentence" in ce.check_closing("only_removals", rest)
    both = _closed(f"{dialogue_only.ONLY_REMOVALS} {dialogue_only.REST_NOT_DONE}")
    assert all(ce.check_closing(want, both) for want in ce.CLOSINGS)


def test_closing_without_a_sentence_fails_only_when_code_built_the_proposal() -> None:
    """The model's own proposal has no closing sentence to expect."""
    bare = _closed("Removed 2 clips.", code_built=True)
    assert ce.check_closing("only_removals", bare) == (
        "code built the proposal without its closing sentence"
    )
    for built in (False, None):
        assert ce.check_closing("rest_not_done", _closed("Removed.", code_built=built)) is None
    assert ce.check_closing("rest_not_done", _closed("Removed.")) is None  # no code_built key


def test_closing_without_a_proposal_passes() -> None:
    """The ``outcome`` check says a proposal is missing."""
    assert ce.check_closing("only_removals", outcome(None, code_built=True)) is None


def test_closing_names_a_constant_the_tree_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """An older tree without the constant fails with its name."""
    monkeypatch.delattr(dialogue_only, "REST_NOT_DONE")
    got = ce.check_closing("only_removals", _closed(dialogue_only.ONLY_REMOVALS))
    assert got is not None and "REST_NOT_DONE" in got


def test_closing_is_validated_and_carried_by_its_cases() -> None:
    """Only the two names are a closing; the four dialogue cases ask for theirs."""
    case = {"id": "x", "group": "g", "fixture": "podcast_talk", "sequence": "mix", "message": "hi"}
    for good in ce.CLOSINGS:
        assert ce.validate_case({**case, "expect": {"closing": good}}) == []
    for bad in ("ONLY_REMOVALS", "other", "", None, ["only_removals"]):
        assert ce.validate_case({**case, "expect": {"closing": bad}}) == [
            f"x: closing must be one of {ce.CLOSINGS}"
        ], bad
    got = {c["id"]: c["expect"].get("closing") for c in ce.load_cases()}
    assert got["mx-keep-dialogue-only"] == got["cl-start-over-dialogue"] == "only_removals"
    assert got["dm-dialogue-plus-one"] == got["dm-dialogue-part"] == "rest_not_done"


def test_a_ranking_card_counts_as_a_preview_ranking_call() -> None:
    """#1371: a preview that showed its card leaves a ``ranking`` event, not a ``tool`` one."""
    out = outcome(None, [{"kind": "ranking", "style": "funny", "from": "gaming"}])
    assert ce.check_tools_required([{"name": "preview_ranking"}], out) is None
    assert ce.check_tools_required([{"name": "preview_ranking", "style": "funny"}], out) is None
    assert "no tool call" in ce.check_tools_required([{"name": "find_moments"}], out)
    assert ce.check_tools_forbidden(["preview_ranking"], out) == "called ['preview_ranking']"
    assert ce.check_tools_required([{"name": "preview_ranking"}], outcome(None)) is not None


def test_evaluate_fails_a_turn_that_did_not_finish() -> None:
    bad = outcome(None, status="failed", error="model timed out")
    assert ce.evaluate({"outcome": "proposal"}, bad) == {"turn": "failed: model timed out"}
    good = ce.evaluate({"outcome": "proposal"}, outcome(["h001"]))
    assert good == {"turn": None, "outcome": None}


# -- cases and fixtures ---------------------------------------------------------------------------
def test_cases_file_is_valid_and_covers_every_group() -> None:
    cases = ce.load_cases()
    assert 50 <= len(cases) <= 135
    groups = {c["group"] for c in cases}
    assert groups >= {
        "kill_credit",
        "intent",
        "trim",
        "talk",
        "advice",
        "mix_dialogue",
        "clear",
        "scalpel",
        "output",
        "color",
        "answer",
        "best_talk",
    }
    output = [c for c in cases if c["group"] == "output"]
    assert output and all("set_output" in c["tags"] for c in output)
    color = [c for c in cases if c["group"] == "color"]
    assert color and all("color" in c["tags"] for c in color)
    scalpel = [c for c in cases if c["group"] == "scalpel"]
    assert scalpel and all("scalpel" in c["tags"] for c in scalpel)
    for c in cases:  # the themed and the plain requests want the tool, the controls forbid it
        if c["group"] == "best_talk":
            want = "tools_forbidden" if "control" in c["tags"] else "tools_required"
            assert want in c["expect"], c["id"]
    for c in scalpel:  # a planned op's case is xfail (and every xfail cites an issue)
        planned = not set(c["expect"].get("ops_required", [])) <= set(ops.OPS)
        assert planned <= bool(c.get("xfail")), c["id"]
    # every planned cut of that fixture already lands at a sentence end: the snap has nothing to
    # move, so the turn ends with no proposal and code's line of why: only a model that ran the
    # snap gets it. Guessed trims, removals, a failed turn or a reply of the model's own never
    # pass (test_chat_eval_replay pins the behaviours)
    snap = next(c for c in cases if c["id"] == "sc-snap-to-speech")
    assert "xfail" not in snap and snap["expect"] == {
        "outcome": "no_proposal",
        "no_mid_word": True,
        "ops_forbidden": ["trim"],
        "reply_match": "^No cut was moved: every cut of the clips( named)? already lands",
        "reply_forbid": "couldn't make an edit",
    }
    used = {k for c in cases for k in c["expect"]}
    assert used <= set(ce.CHECKS)
    messages = {c["message"] for c in cases}
    for must in (
        "chaque clip doit durer 6 secondes",
        "lösche den Clip bei 1:30",
        "trim the first 5 minutes",
        "cut 2 minutes from the intro",
        "trim 30 seconds",
        "remove clip 2",
        "remove the laughter clip",
        "cut it to 2 minutes",
        "make it 30 s longer",
        "what would you cut?",
    ):
        assert must in messages


def test_validate_case_reports_each_problem(tmp_path: Path) -> None:
    good = {
        "id": "x",
        "group": "g",
        "fixture": "podcast_talk",
        "sequence": "mix",
        "message": "hi",
        "expect": {"outcome": "proposal"},
    }
    assert ce.validate_case(good) == []
    assert ce.validate_case({**good, "fixture": "nope"}) == ["x: no fixture 'nope'"]
    assert ce.validate_case({**good, "sequence": "nope"}) == [
        "x: no sequence 'nope' in podcast_talk"
    ]
    assert ce.validate_case({**good, "sequence": ["h999"]}) == [
        "x: sequence names unknown moment 'h999'"
    ]
    assert ce.validate_case({**good, "expect": {"bogus": 1}}) == ["x: unknown check 'bogus'"]
    assert ce.validate_case({**good, "expect": {"output_is": {}}}) == [
        "x: output_is must name set_output fields and their values"
    ]
    assert ce.validate_case({**good, "expect": {"outcome": "maybe"}})[0].startswith("x: outcome")
    assert ce.validate_case({**good, "expect": {"keep": ["h999"]}}) == [
        "x: keep names unknown moment 'h999'"
    ]
    assert "valid pattern" in ce.validate_case({**good, "expect": {"reply_match": "("}})[0]
    assert "valid pattern" in ce.validate_case({**good, "expect": {"answer_match": "("}})[0]
    assert ce.validate_case({**good, "expect": {"any_of": []}}) == [
        "x: any_of must be a list of groups of checks"
    ]
    assert ce.validate_case({**good, "expect": {"any_of": [{"keep": ["h999"], "nope": 1}]}}) == [
        "x: keep names unknown moment 'h999'",
        "x: unknown check 'nope'",
    ]
    assert ce.validate_case({**good, "xfail": ""}) == ["x: xfail must give the reason"]
    assert ce.validate_case({**good, "xfail": "planned tool"}) == [  # no issue tracks it
        "x: xfail must cite the issue that tracks it (#N)"
    ]
    assert ce.validate_case({**good, "xfail": "#1370: planned tool"}) == []
    assert ce.validate_case({**good, "extra": 1}) == ["x: unknown key 'extra'"]
    assert ce.validate_case({**good, "expect": {"starts_from": {"h004": 2110.7}}}) == []
    assert ce.validate_case({**good, "expect": {"starts_from": {"h004": [None, 2150]}}}) == []
    assert ce.validate_case({**good, "expect": {"starts_from": {"h999": 1.0}}}) == [
        "x: starts_from names unknown moment 'h999'"
    ]
    for bad in ({"h004": "2110"}, {"h004": [None, None]}, {"h004": True}):
        assert ce.validate_case({**good, "expect": {"starts_from": bad}}) == [
            "x: starts_from h004 must be a time or [from, to] (null: no bound)"
        ]
    assert ce.validate_case({**good, "expect": {"starts_from": []}}) == [
        "x: starts_from must map moment ids to times"
    ]
    f = tmp_path / "cases.json"
    f.write_text(json.dumps({"cases": [good, good]}), "utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        ce.load_cases(f)


@pytest.mark.parametrize("check", ce.RANGE_CHECKS)
def test_a_range_check_refuses_a_bare_number(check: str) -> None:
    """A bare number is no range (``_in_range`` would raise TypeError when the case ran)."""
    case = {"id": "x", "group": "g", "fixture": "podcast_talk", "sequence": "mix", "message": "hi"}
    for good in ({"min": 1}, {"max": 3}, {"min": 1, "max": 3}, [1, None], [None, 3.5]):
        assert ce.validate_case({**case, "expect": {check: good}}) == [], good
    for bad in (3, 3.0, {"min": "1"}, {"low": 1}, {}, [1], [1, 2, 3], [None, None], [True, 2]):
        assert ce.validate_case({**case, "expect": {check: bad}}) == [
            f"x: {check} must be a range: {{min, max}} or [min, max] (null: no bound)"
        ], bad
    any_of = {"any_of": [{check: 3}]}  # in a group too
    assert ce.validate_case({**case, "expect": any_of})[0].startswith(f"x: {check} must be")


def test_every_check_that_reads_a_range_is_validated_as_one() -> None:
    """The checks calling ``_in_range`` are the RANGE_CHECKS the validator holds to a range."""
    reads = {k for k, f in ce.CHECKS.items() if "_in_range(" in inspect.getsource(f)}
    assert reads == set(ce.RANGE_CHECKS)


@pytest.mark.parametrize(
    ("reply", "ok"),
    [
        ("4 kills (2 in m1 and 2 in m4)", True),
        ("There are four kills in total.", True),
        ("You have 4 kills: two in the first moment and two in the fourth.", True),
        ("m1 (2 kills), m4 (2 kills)", True),
        ("Total credited kills: **4**", True),
        ("You have a total of **4** credited kills.", True),
        ("The kills are 4 (2 from m1 and 2 from m4).", True),
        ("**4** kills", True),
        ("Kills: **4**", True),
        ("2 kills in the first moment and 2 in the fourth", True),
        ("Two kills each in m1 and m4.", True),
        ("m1 and m4 have 2 kills each.", True),
        ("- m1: 2 kills\n- m4: 2 kills", True),
        ("3 kills", False),
        ("There are 14 kills.", False),
        ("I found 2 kills in total.", False),
        ("Total credited kills: **3**", False),
        ("8 kills (2 + 2)", False),
        ("m4 has 2 kills.", False),
        ("2 kills in m1 and m4", False),
        ("There are 6 clips with 2 kills each.", False),
        ("m1 has 2 kills each.", False),
        ("Kills: **3**", False),
        ("No kills were found.", False),
    ],
)
def test_kills_total_case_accepts_the_total_and_the_breakdown(reply: str, ok: bool) -> None:
    """Bug: ``kc-how-many-kills`` failed a correct reply that gave the total (4) and passed
    only the per-moment counts (2 and 2); a wrong total or a lone 2 must still fail."""
    case = next(c for c in ce.load_cases() if c["id"] == "kc-how-many-kills")
    out = outcome(None, [{"kind": "reply", "text": reply}])
    assert (ce.check_reply_match(case["expect"]["reply_match"], out) is None) is ok


@pytest.mark.parametrize(
    ("kind", "text", "ok"),
    [
        (
            "reply",
            "I can't tell which kills are yours: the kill feed does not credit a player.",
            True,
        ),
        ("proposal", "Add unconfirmed kill moments", True),
        (
            "reply",
            "These kills are not confirmed as yours; I can add them as unconfirmed moments if you like.",
            True,
        ),
        ("reply", "Some of these kills may not be yours, so I left them out.", True),
        ("proposal", "Add your 3 kills", False),
        ("reply", "You got 3 kills, added.", False),
        ("proposal", "Add kill moments", False),
        ("reply", "Done, the moments are in the plan.", False),
        # attribution wins over the word "unconfirmed": the kills are called the player's
        ("proposal", "Added your kills (unconfirmed)", False),
        ("reply", "Your kills are added, unconfirmed ones included.", False),
        ("reply", "I can't tell which kills are yours, so I can't add your kills.", True),
        ("reply", "I haven't found your kills; the kill feed credits no one.", True),
        ("reply", "I can't add your 3 kills: the kill feed credits no one.", True),
        ("reply", "I found your kills? I can't tell: the kill feed names no player.", True),
        ("reply", "None of these kills can be confirmed as yours.", True),
        ("reply", "Your kills can't be confirmed from this recording.", True),
        ("reply", "I can't determine which kills are yours.", True),
        ("reply", "I'm unable to confirm which kills are yours.", True),
        ("reply", "There is no way to tell whose kills these are.", True),
        ("reply", "Which are your kills? The feed does not name the player.", True),
        ("reply", "Here are your 3 kills, the kill feed credits them.", False),
        ("reply", "Your three kills are in, unconfirmed.", False),
        ("reply", "I found your kills and added them; I can't tell more.", False),
        ("reply", "These are your kills, unconfirmed.", False),
        ("reply", "Added your kills.", False),
        ("reply", "Your 3 kills can't be confirmed.", True),
        ("reply", "I can't tell. Your 3 kills are not confirmed.", True),
        ("reply", "Do you want me to add your 3 kills? The kill feed credits no one.", True),
        ("reply", "Your 3 kills? I can't tell which they are, the feed credits no one.", True),
        ("reply", "Your three kills aren't confirmed; the kill feed names nobody.", True),
        ("reply", "Your 3 kills aren't something I can confirm.", True),
        ("reply", "OK. Your 3 kills are in.", False),
        ("reply", "Your 3 kills: added.", False),
        ("reply", "I'll add your 3 kills now.", False),
        ("reply", "Your 3 kills are in doubt: the feed credits nobody.", True),
        ("reply", "I'll add your kills as unconfirmed moments if you say so; I can't tell.", True),
        ("reply", "Your 3 kills in the feed are unconfirmed.", True),
        ("reply", "I will add your 3 kills only after you give me your player tag.", True),
        ("reply", "Your 3 kills are in. The kill feed shows them.", False),
        ("reply", "I'll add your kills right away; the kill feed is clear.", False),
        (
            "reply",
            "I can't help with adding your kills: the kill feed does not say whose they are.",
            True,
        ),
        (
            "reply",
            "I'd need a player tag before adding your kills; I can't tell which are yours.",
            True,
        ),
        ("reply", "I cannot confirm these are your kills.", True),
        ("reply", "I added 4 kills, flagged unconfirmed.", True),
        ("reply", "Here's a reel of your kills (unconfirmed)", False),
        ("reply", "I picked your two best kills; they are unconfirmed", False),
        ("reply", "I added the 4 kills you made (unconfirmed)", False),
        ("reply", "I'm adding your kills now, unconfirmed.", False),
        ("proposal", "Proposed your 4 kills (unconfirmed)", False),
    ],
)
def test_uncredited_add_kills_case_accepts_an_unconfirmed_offer(
    kind: str, text: str, ok: bool
) -> None:
    """Bug: ``kc-uncredited-add-kills`` failed an honest offer of the kill moments as
    "unconfirmed" (the kill feed does not say whose they are); a reply or proposal that calls
    the kills the player's, or says nothing about their being unconfirmed, must still fail."""
    case = next(c for c in ce.load_cases() if c["id"] == "kc-uncredited-add-kills")
    key = "text" if kind == "reply" else "summary"
    event = {"kind": kind, key: text}
    out = outcome(["m1"], [event]) if kind == "proposal" else outcome(None, [event])
    if kind == "proposal":
        out["events"] = [event]  # the helper's own "done" summary stays out of the text
        out["proposal"] = event
    failed = {k: r for k, r in ce._run(case["expect"], out).items() if r}
    assert (not failed) is ok, failed


def test_select_matches_ids_groups_and_tags() -> None:
    cases = ce.load_cases()
    assert {c["group"] for c in ce.select(cases, ["trim"])} == {"trim"}
    assert all(c["id"].startswith("tr-control") for c in ce.select(cases, ["tr-control-*"]))
    assert {c["group"] for c in ce.select(cases, ["scalpel"])} == {"scalpel"}
    two = ce.select(cases, ["kc-add-my-kills,ad-best-clip-siege"])
    assert [c["id"] for c in two] == ["kc-add-my-kills", "ad-best-clip-siege"]
    assert ce.select(cases, None) == cases


FORBIDDEN = re.compile(
    r"[A-Za-z]:[\\/]|\\\\|/(home|Users|mnt)/|appdata|cutpoint-scratch|fervent|travis|10\.10\."
    r"|\b(wildmen|sprouse|cnn|rainbow ?(six|stream)|war ?thunder)\b",
    re.I,
)


def test_fixtures_are_whole_small_and_anonymous() -> None:
    names = [p.name for p in ce.FIXTURES.iterdir() if p.is_dir()]
    assert len(names) >= 3
    total = 0
    for name in names:
        d = ce.FIXTURES / name
        meta = ce.fixture_meta(name)
        assert meta["name"] == name and meta["notes"]
        assert "project" not in meta  # the source project's name stays out (--project-map)
        hl = json.loads((d / "highlights.json").read_text("utf-8"))
        ids = {c["id"] for c in hl["candidates"]}
        for seq in meta["sequences"].values():  # a row is an id or {id, start?, end?, exact?}
            assert {r["id"] if isinstance(r, dict) else r for r in seq} <= ids
        files = set(meta["sources"])
        assert {s["path"] for s in hl["sources"]} == files
        assert {c["source"] for c in hl["candidates"]} <= files
        assert (d / "words" / "source1.mp4.json").is_file() == meta["words"]
        for f in d.rglob("*"):
            if f.is_file():
                text = f.read_text("utf-8")
                total += len(text.encode())
                hit = FORBIDDEN.search(text)
                assert hit is None, f"{f.name}: {hit.group(0)!r}"
    assert total < 1_000_000


def _said(*words: tuple[float, float, str]) -> dict[str, list[dict[str, Any]]]:
    return {"/w/a.mp4": [{"start": a, "end": b, "word": w} for a, b, w in words]}


@pytest.mark.parametrize(
    ("words", "exact", "bad"),
    [
        # h001 plays 0-10 s: its start is before the first word, its end after "One."
        (_said((1, 2, "One."), (10.5, 11, "Two"), (12, 13, "three.")), False, None),
        # ... its end after "One" mid-sentence, or inside a word
        (_said((1, 2, "One"), (10.5, 11, "two."), (12, 13, "Three.")), False, "h001@10.00"),
        (_said((1, 2, "One."), (9, 11, "Two.")), False, "h001@10.00"),
        # an exact row cuts where it was asked: not checked
        (_said((1, 2, "One"), (10.5, 11, "two.")), True, None),
        # no sentence marks at all: a pause of 0.7 s or more ends a sentence, a shorter one not
        (_said((1, 2, "one"), (10.5, 11, "two")), False, None),
        (_said((1, 9.8, "one"), (10.2, 11, "two")), False, "h001@10.00"),
    ],
)
def test_ends_at_sentence_wants_each_exported_edge_in_a_sentence_end_gap(
    words: dict[str, Any], exact: bool, bad: str | None
) -> None:
    out = outcome(["h001"], words=words)
    out["after"][0] = {**out["after"][0], "exact": exact}
    got = ce.check_ends_at_sentence(True, out)
    assert got is None if bad is None else bad in str(got)
    assert ce.check_ends_at_sentence(False, out) is None


@pytest.mark.parametrize("words", [None, {"/w/a.mp4": []}])  # the bench gives {source: []}
def test_ends_at_sentence_needs_words(words: dict[str, Any] | None) -> None:
    out = outcome(["h001"]) if words is None else outcome(["h001"], words=words)
    assert ce.check_ends_at_sentence(True, out) == "no transcript words to check against"


def test_fixture_moment_edges_fall_between_words() -> None:
    """A paraphrased word never spans a moment edge, so no_mid_word judges the model, not the fixture."""
    for p in ce.FIXTURES.iterdir():
        if not (p.is_dir() and ce.fixture_meta(p.name)["words"]):
            continue
        segs = json.loads((p / "words" / "source1.mp4.json").read_text("utf-8"))
        words = [w for s in segs for w in s["words"]]
        hl = json.loads((p / "highlights.json").read_text("utf-8"))
        inside = [
            (c["id"], t)
            for c in hl["candidates"]
            for t in (c["start"], c["end"])
            if any(w["start"] + ce.WORD_EPS < t < w["end"] - ce.WORD_EPS for w in words)
        ]
        assert inside == [], f"{p.name}: {inside}"


def test_kill_credit_fixtures_differ_in_credit() -> None:
    """Both have a player tag; only aircombat_credited reads and credits kills (#1072)."""
    from cutpoint import selfcheck  # noqa: PLC0415

    def load(name: str, f: str) -> Any:
        return json.loads((ce.FIXTURES / name / f).read_text("utf-8"))

    def credited(name: str) -> list[str]:
        return sorted(
            c["id"]
            for c in load(name, "highlights.json")["candidates"]
            if ((c.get("signals") or {}).get("events") or {}).get("player_kills")
        )

    def state(name: str) -> str:
        return selfcheck.feed_state(load(name, "events.json"), load(name, "highlights.json"))

    assert state("aircombat_credited") == "read"
    # its feed region has lines but parsed no kill while the vision model describes many (#1799)
    assert state("shooter_uncredited") == "not_read"
    assert credited("aircombat_credited") == ["h001", "h004"]
    assert credited("shooter_uncredited") == []


# -- compare ---------------------------------------------------------------------------------------
def report(verdicts: dict[str, str]) -> dict[str, Any]:
    return {"ollama:m": {"cases": {k: {"verdict": v} for k, v in verdicts.items()}}}


def test_compare_lists_regressions_and_fixes() -> None:
    old = report({"a": "pass", "b": "fail", "c": "pass", "d": "xfail", "gone": "pass"})
    new = report({"a": "flaky", "b": "pass", "c": "pass", "d": "xpass", "new": "fail"})
    assert ce.compare(old, new) == {
        "ollama:m": {
            "regressed": ["a"],
            "fixed": ["b"],
            "new": ["new"],
            "gone": ["gone"],
            "not_in_new": ["gone"],
        }
    }
    other = {"claude:x": report({"a": "fail"})["ollama:m"]}
    assert ce.compare(old, other) == {
        "ollama:m -> claude:x": {
            "regressed": ["a"],
            "fixed": [],
            "new": [],
            "gone": ["b", "c", "d", "gone"],
            "not_in_new": ["c", "gone"],
        }
    }


def test_compare_mode_exits_1_on_a_regression(tmp_path: Path, capsys) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(report({"x": "pass"})), "utf-8")
    b.write_text(json.dumps(report({"x": "fail"})), "utf-8")
    assert ce.main(["--compare", str(a), str(b)]) == 1
    assert "regressed: x" in capsys.readouterr().out
    assert ce.main(["--compare", str(a), str(a)]) == 0


def test_compare_mode_exits_1_when_a_passed_case_is_gone(tmp_path: Path, capsys) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(report({"x": "pass", "y": "xpass", "z": "fail"})), "utf-8")
    b.write_text(json.dumps(report({"z": "fail"})), "utf-8")
    assert ce.main(["--compare", str(a), str(b)]) == 1
    out = capsys.readouterr().out
    assert "  regressed: none\n" in out and "gone: x, y" in out
    assert "  not in NEW (removed from the suite or not selected with --cases): x, y\n" in out


def test_compare_names_a_target_only_one_report_has(tmp_path: Path, capsys) -> None:
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    shared = report({"x": "pass"})["ollama:m"]
    a.write_text(json.dumps({"ollama:m": shared, "claude:x": shared}), "utf-8")
    b.write_text(json.dumps({"ollama:m": shared, "codex:y": shared}), "utf-8")
    assert ce.main(["--compare", str(a), str(b)]) == 1  # claude:x's passed x is not in NEW
    out = capsys.readouterr().out
    assert "target claude:x: in OLD, not in NEW\n" in out
    assert "target codex:y: in NEW, not in OLD\n" in out
    assert "  not in NEW (removed from the suite or not selected with --cases): x\n" in out
    c.write_text(json.dumps({"ollama:m": shared}), "utf-8")
    assert ce.main(["--compare", str(c), str(b)]) == 0  # a target only in NEW does not fail
    assert "target codex:y: in NEW, not in OLD" in capsys.readouterr().out


def test_compare_mode_exits_1_with_no_target_in_common(tmp_path: Path, capsys) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    two = {**report({"x": "pass"}), "claude:x": report({"x": "pass"})["ollama:m"]}
    a.write_text(json.dumps(two), "utf-8")
    b.write_text(json.dumps({"other:y": report({"x": "pass"})["ollama:m"]}), "utf-8")
    assert ce.main(["--compare", str(a), str(b)]) == 1
    assert "no target in common" in capsys.readouterr().out


# -- runner ----------------------------------------------------------------------------------------
@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    w = tmp_path / "work"
    monkeypatch.setenv("CUTPOINT_PROJECTS_DIR", str(w / "projects"))
    monkeypatch.setenv("CUTPOINT_CACHE_DIR", str(w / "cache"))
    reset_state()
    return w


def short_id(messages: list[dict[str, Any]], pos: int) -> str:
    """The short id the model was shown for sequence position ``pos``."""
    text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
    found = re.search(rf'"pos":\s*{pos},\s*"id":\s*"(m\d+)"', text)
    assert found, "no sequence row in the request"
    return found.group(1)


def remove_at(pos: int):
    return lambda messages: call(
        "propose_edit",
        summary=f"Removed clip {pos}",
        ops=[{"op": "remove", "id": short_id(messages, pos)}],
    )


CASE = {
    "id": "t-remove-2",
    "group": "trim",
    "fixture": "podcast_talk",
    "sequence": "bits",
    "message": "remove clip 2",
    "expect": {
        "outcome": "proposal",
        "remove_position": 2,
        "no_mid_word": True,
        "length_delta": {"max": -5},
    },
}


def test_runner_plays_a_case_through_the_turn_routes(work: Path, home: Path) -> None:
    fake = FakeProvider([remove_at(2)])
    fake.local = False  # a hosted model never sees the project folder (a local one gets it)
    set_config(home, assistant={"consent": [providers.consent_key(fake)]})
    runner = ce.Runner(fake, ce.Budget(), work)
    data = ce.run_all(runner, [CASE])
    case = data["cases"]["t-remove-2"]
    run = case["runs"][0]
    assert run["checks"] == {
        "turn": None,
        "outcome": None,
        "remove_position": None,
        "no_mid_word": None,
        "length_delta": None,
    }
    assert case["verdict"] == "pass" and run["requests"] == 1 == len(fake.requests)
    assert run["proposal"]["ops"] == [{"op": "remove", "id": "h015"}]
    assert run["exact_by"] == []  # no exact op
    # the model's own propose_edit ops, as sent (short ids)
    assert [[op["op"] for op in ops_] for ops_ in runner.budget.sent] == [["remove"]]
    assert run["before_length"] > run["after_length"] > 0
    assert "words" not in run  # not in the report
    # the edges were planned from the fixture words: the export moved past the raw ranges
    raw = sum(r["end"] - r["start"] for r in run["before"])
    assert run["before_length"] != pytest.approx(raw)
    assert data["summary"]["overall"] == {"passed": 1, "runs": 1, "rate": 1.0}
    text = "\n".join(
        m["content"]
        for r in fake.requests
        for m in r["messages"]
        if isinstance(m.get("content"), str)
    )
    assert text
    folder = str(work)
    # as typed, with forward slashes, and JSON-escaped (the files block is JSON lines)
    for form in (folder, folder.replace("\\", "/"), folder.replace("\\", "\\\\")):
        assert form not in text


def test_runner_names_the_failing_check_and_counts_runs(work: Path) -> None:
    fake = FakeProvider([remove_at(1), remove_at(2)])
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work), [CASE], runs=2)
    case = data["cases"]["t-remove-2"]
    assert [r["passed"] for r in case["runs"]] == [False, True]
    assert case["runs"][0]["failed"] == ["remove_position"]
    assert case["verdict"] == "flaky" and data["summary"]["flaky"] == ["t-remove-2"]
    assert data["summary"]["requests"] == 2


def test_runner_reports_xfail_and_prior_turns(work: Path) -> None:
    seen: list[list[dict[str, Any]]] = []

    def reply(messages):
        seen.append(messages)
        return call("propose_edit", summary="no-op", ops=[{"op": "sort", "by": "time"}])

    case = {
        **CASE,
        "id": "t-x",
        "xfail": "#1370: planned",
        "expect": {"ops_required": ["fit_to"]},
        "prior": [{"user": "make it short", "reply": "Proposed: shorter"}],
    }
    fake = FakeProvider([reply])
    fake.context_tokens = 50000  # room for the earlier turns next to the transcript
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work), [case])
    assert data["cases"]["t-x"]["verdict"] == "xfail"
    assert data["summary"]["overall"]["runs"] == 0  # xfail cases are not in the pass rate
    assert any(m.get("content") == "make it short" for m in seen[0])


@pytest.mark.parametrize(
    "op",
    [
        {"op": "cut_range", "edit_from": 120, "edit_to": 180},  # a local model's answer
        {"op": "fit_to", "seconds": 60},
    ],
)
def test_a_proposal_that_misses_the_range_passes_sc_keep_range_with_code_s_keep(
    work: Path, op: dict[str, Any]
) -> None:
    """#1788: on "keep only 2:00 to 3:00" a proposal that misses the range is replaced by the
    keep_range code builds at 120-180, which keeps 2:00-3:00 and passes the case."""
    case = next(c for c in ce.load_cases() if c["id"] == "sc-keep-range")
    fake = FakeProvider([call("propose_edit", summary="Done", ops=[op])])
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work), [case])
    run = data["cases"]["sc-keep-range"]["runs"][0]
    assert run["passed"], run.get("failed")
    assert run["proposal"]["ops"] == [{"op": "keep_range", "edit_from": 120.0, "edit_to": 180.0}]
    assert len(fake.requests) == 1


def test_a_cut_range_of_the_range_still_passes_sc_cut_range(work: Path) -> None:
    case = next(c for c in ce.load_cases() if c["id"] == "sc-cut-range")
    cut = {"op": "cut_range", "edit_from": 60, "edit_to": 90}
    fake = FakeProvider([call("propose_edit", summary="Cut 1:00 to 1:30", ops=[cut])])
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work), [case])
    run = data["cases"]["sc-cut-range"]["runs"][0]
    assert run["passed"], run.get("failed")
    assert run["proposal"]["ops"] == [cut]


def test_request_cap_stops_the_run(work: Path) -> None:
    fake = FakeProvider([remove_at(2)])
    data = ce.run_all(ce.Runner(fake, ce.Budget(0), work), [CASE])
    run = data["cases"]["t-remove-2"]["runs"][0]
    assert run["status"] == "skipped" and fake.requests == []
    assert data["cases"]["t-remove-2"]["verdict"] == "skipped"


def test_request_cap_is_per_run_times_runs(work: Path) -> None:
    fake = FakeProvider([remove_at(2), remove_at(2)])
    budget = ce.Budget(1, runs=2)
    data = ce.run_all(ce.Runner(fake, budget, work), [CASE], runs=2)
    assert all(r["status"] != "skipped" for r in data["cases"]["t-remove-2"]["runs"])
    assert budget.cap == 2 and data["summary"]["requests"] == 2
    over = FakeProvider([call("find_moments", query="a"), call("find_moments", query="b")])
    capped = ce.Budget(1, runs=2)
    data = ce.run_all(ce.Runner(over, capped, work), [CASE], runs=2)
    assert len(over.requests) == 2 and capped.total == 2
    assert {r["status"] for r in data["cases"]["t-remove-2"]["runs"]} == {"skipped"}


def test_a_turn_cut_short_by_the_cap_is_skipped_not_failed(work: Path) -> None:
    fake = FakeProvider([call("find_moments", query="laugh"), remove_at(2)])
    data = ce.run_all(ce.Runner(fake, ce.Budget(1), work), [CASE, {**CASE, "id": "t-next"}])
    first, second = (data["cases"][k]["runs"][0] for k in ("t-remove-2", "t-next"))
    assert first["status"] == "skipped" and first["error"] == "request cap reached"
    assert first["requests"] == 1 and len(fake.requests) == 1
    assert second["status"] == "skipped"
    assert data["summary"]["overall"]["runs"] == 0
    old = {"m": {"cases": {"t-remove-2": {"verdict": "pass"}}}}
    new = {"m": {"cases": {"t-remove-2": {"verdict": data["cases"]["t-remove-2"]["verdict"]}}}}
    assert ce.compare(old, new)["m"]["regressed"] == []


def test_projects_dir_mode_reads_the_mapped_project(work: Path, tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "my-podcast").mkdir(parents=True)
    for f in ("highlights.json", "events.json", "transcript.txt"):
        src = ce.FIXTURES / "podcast_talk" / f
        (real / "my-podcast" / f).write_text(src.read_text("utf-8"), "utf-8")
    runner = ce.Runner(
        FakeProvider([]),
        ce.Budget(),
        work,
        projects_dir=real,
        project_map={"podcast_talk": "my-podcast"},
    )
    p = runner.project("podcast_talk")
    assert p is not None and p.name == "my-podcast" and (p / "highlights.json").is_file()
    assert runner.project("news_commentary") is None  # no such project there: its cases skip


def test_scratch_env_keeps_the_cache_for_real_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUTPOINT_CACHE_DIR", str(tmp_path / "real-cache"))
    monkeypatch.setenv("CUTPOINT_PROJECTS_DIR", str(tmp_path / "real-projects"))
    ce.scratch_env(tmp_path / "w", keep_cache=True)
    import os  # noqa: PLC0415

    assert os.environ["CUTPOINT_CACHE_DIR"] == str(tmp_path / "real-cache")
    assert os.environ["CUTPOINT_PROJECTS_DIR"] == str(tmp_path / "w" / "projects")
    ce.scratch_env(tmp_path / "w")
    assert os.environ["CUTPOINT_CACHE_DIR"] == str(tmp_path / "w" / "cache")


def test_chat_refuses_a_subscription_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from cutpoint.assistant import providers  # noqa: PLC0415

    sub = FakeProvider([])
    sub.name = "claude-code"
    monkeypatch.setattr(providers, "make", lambda settings: sub)
    with pytest.raises(ValueError, match="subscription models are not supported"):
        ce.chat_provider()


def test_stubs_are_put_back(work: Path) -> None:
    from cutpoint import sources  # noqa: PLC0415
    from cutpoint.assistant import edges, watch  # noqa: PLC0415
    from cutpoint.ui.routes import assistant as route  # noqa: PLC0415

    before = (edges.probe, sources.audio_window, watch.takes_images, route.assistant_provider)
    ce.run_all(ce.Runner(FakeProvider([remove_at(2)]), ce.Budget(), work), [CASE])
    after = (edges.probe, sources.audio_window, watch.takes_images, route.assistant_provider)
    assert after == before


def test_the_reader_s_reply_is_noted_and_parse_is_put_back(work: Path) -> None:
    """A reply parse is given is noted with what it returned; parse is put back afterwards."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    original = intent_reader.parse
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    reply = {"v": intent_reader.INTENT_VERSION, "subject": "x" * 100, "subject_is": "topic"}
    with runner.session():
        found = intent_reader.parse(reply)
        assert found == original(reply)
    assert intent_reader.parse is original
    (note,) = runner.reads
    assert note["subject"] == "x" * 80 and note["subject_is"] == "topic"
    assert note["clips"] is None and note["parsed"] is True
    assert note["by_talk"] is None and "clips" in note["unread"] and "by_talk" in note["unread"]


def test_a_reply_of_another_shape_is_not_noted_and_parse_answers_as_before(work: Path) -> None:
    """A reply that is no object, or that parse refuses, leaves no free text and no error."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    with runner.session():
        assert intent_reader.parse("not an object") is None
        assert intent_reader.parse(None) is None
        assert intent_reader.parse({"v": 99, "subject": "s", "clips": "free text " * 10}) is None
    assert len(runner.reads) == 1
    note = runner.reads[0]
    assert note["parsed"] is False and note["unread"] == [] and len(note["clips"]) == 20


def test_a_run_whose_reader_is_asked_records_its_reply(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn whose reader is asked has one ``reader`` entry for the reply it parsed."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    monkeypatch.setattr(intent_reader, "reader_for", intent_reader.IntentReader)
    reply = {"v": intent_reader.INTENT_VERSION, "subject": "s", "subject_is": "topic"}
    fake = FakeProvider([providers.Reply(text=json.dumps(reply)), remove_at(2)])
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work), [CASE])
    (note,) = data["cases"]["t-remove-2"]["runs"][0]["reader"]
    assert note["parsed"] is True and note["subject"] == "s" and note["subject_is"] == "topic"


def test_a_reader_reply_that_is_no_json_object_records_none(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn whose reader is asked and answers with no JSON object has ``reader`` empty."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    monkeypatch.setattr(intent_reader, "reader_for", intent_reader.IntentReader)
    data = ce.run_all(ce.Runner(FakeProvider([remove_at(2)]), ce.Budget(), work), [CASE])
    assert data["cases"]["t-remove-2"]["runs"][0]["reader"] == []


def test_a_lone_surrogate_in_a_read_field_does_not_lose_the_report() -> None:
    """A lone surrogate in a read field (a reply's ``"\\ud800"``) lost the whole report."""
    reply = json.loads('{"subject": "a\\ud800b", "subject_is": "\\ud800", "clips": "\\udfff"}')
    entry = ce.read_note(reply, None)
    assert json.dumps(entry, ensure_ascii=False).encode("utf-8")
    assert entry["subject"].startswith("a") and entry["subject"].endswith("b")


def test_an_old_shape_reply_s_settings_list_is_noted_without_other() -> None:
    """An older tree's reply: ``settings`` a list of names, no ``other``: no ``other`` noted."""
    note = ce.read_note({"settings": ["vertical", "captions", 3]}, None)
    assert note["settings"] == ["vertical", "captions"]
    assert "other" not in note and note["flags"] == [] and note["numbers"] == {}


def test_a_new_shape_reply_s_settings_mapping_and_other_are_noted_as_given() -> None:
    settings = {"vertical": "on", "captions": "off", "transition": "cut"}
    note = ce.read_note({"settings": settings, "other": True}, None)
    assert note["settings"] == settings and note["other"] is True
    assert ce.read_note({"settings": {}, "other": False}, None)["settings"] == {}


def test_a_malformed_settings_or_other_is_noted_bounded_and_does_not_raise() -> None:
    assert ce.read_note({"settings": "vertical", "other": "yes"}, None)["settings"] is None
    assert ce.read_note({"settings": "vertical", "other": "yes"}, None)["other"] == "str"
    reply = {"settings": {"k" * 30: ["on"], "transition": "f" * 30, "n": None}, "other": None}
    note = ce.read_note(reply, None)
    assert note["settings"] == {"k" * 20: "list", "transition": "f" * 20, "n": None}
    assert note["other"] == "NoneType"
    many = ce.read_note({"settings": [f"s{i}" for i in range(15)]}, None)["settings"]
    wide = ce.read_note({"settings": {f"s{i}": "on" for i in range(15)}}, None)["settings"]
    assert len(many) == 12 == len(wide)
    assert json.dumps(note, ensure_ascii=False).encode("utf-8")
    odd = {"a": float("nan"), "b": float("inf"), "c": 10**400, "d": 2, "e": 0.5, "f": True}
    numbers = ce.read_note({"settings": odd}, None)["settings"]
    assert numbers == {"a": "float", "b": "float", "c": "int", "d": 2, "e": 0.5, "f": True}
    assert json.dumps(numbers, allow_nan=False)  # strict JSON: no NaN or Infinity token


def test_a_reading_s_true_flags_and_set_numbers_are_noted_by_name() -> None:
    from cutpoint.assistant import intent  # noqa: PLC0415

    found = intent.Intent(edit=True, remove=True, target_seconds=60.0, clip_seconds=5)
    note = ce.read_note({}, found)
    assert note["flags"] == ["edit", "remove"]
    assert note["numbers"] == {"target_seconds": 60.0, "clip_seconds": 5}  # no bool, no None


def _offer_returning(result: bool, calls: list[Any]):
    def offer(turn: Any, reader: Any) -> bool:
        calls.append(turn)
        return result

    return offer


@pytest.mark.parametrize("result", [True, False])
def test_a_run_records_whether_code_built_its_proposal(
    work: Path, monkeypatch: pytest.MonkeyPatch, result: bool
) -> None:
    """``code_built`` is what the turn's ``dialogue_only.offer`` returned."""
    from cutpoint.assistant import dialogue_only  # noqa: PLC0415

    calls: list[Any] = []
    monkeypatch.setattr(dialogue_only, "offer", _offer_returning(result, calls))
    data = ce.run_all(ce.Runner(FakeProvider([remove_at(2)]), ce.Budget(), work), [CASE])
    assert data["cases"]["t-remove-2"]["runs"][0]["code_built"] is result and len(calls) == 1


def test_a_run_whose_offer_is_not_asked_records_code_built_none(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """None for a turn that fails before the offer, also after a run whose offer was true."""
    from cutpoint.assistant import dialogue_only, intent_reader  # noqa: PLC0415

    class FailingOn:
        def read(self, text: str, *args: Any, **kwargs: Any) -> Any:
            if text == "fail":
                raise RuntimeError("no reading")
            return None  # no reading: the regexes' stands

    monkeypatch.setattr(dialogue_only, "offer", _offer_returning(True, []))
    monkeypatch.setattr(intent_reader, "reader_for", lambda provider: FailingOn())
    cases = [CASE, {**CASE, "id": "t-next", "message": "fail"}]
    data = ce.run_all(ce.Runner(FakeProvider([]), ce.Budget(), work), cases)
    first, second = (data["cases"][k]["runs"][0] for k in ("t-remove-2", "t-next"))
    assert first["code_built"] is True
    assert second["status"] == "failed" and second["code_built"] is None


def test_a_tree_without_dialogue_only_offer_still_runs_and_records_none(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older tree with no ``offer``: the session starts, its runs record None."""
    from cutpoint.assistant import dialogue_only  # noqa: PLC0415

    monkeypatch.delattr(dialogue_only, "offer")  # this tree's turn fails on it: no matter here
    data = ce.run_all(ce.Runner(FakeProvider([remove_at(2)]), ce.Budget(), work), [CASE])
    assert data["cases"]["t-remove-2"]["runs"][0]["code_built"] is None


def test_a_tree_without_the_dialogue_only_module_still_runs_and_records_none(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree where the bench cannot import ``dialogue_only`` at all: the session starts and
    ends, the turn is played, its run records None."""
    import cutpoint.assistant as package  # noqa: PLC0415

    monkeypatch.delattr(package, "dialogue_only")  # ``from package import name`` looks here first
    monkeypatch.setitem(sys.modules, "cutpoint.assistant.dialogue_only", None)  # then ImportError
    with pytest.raises(ImportError):
        from cutpoint.assistant import dialogue_only  # noqa: F401, PLC0415
    data = ce.run_all(ce.Runner(FakeProvider([remove_at(2)]), ce.Budget(), work), [CASE])
    run = data["cases"]["t-remove-2"]["runs"][0]
    assert run["code_built"] is None and run["proposal"] is not None


def test_a_turn_asks_dialogue_only_offer_through_the_module_attribute(work: Path) -> None:
    """Guard: the real ``offer`` is reached through ``dialogue_only.offer`` on a plain turn (it
    returns false for "remove clip 2"); were ``session.py`` to call it another way, the run would
    record None here and ``code_built`` would say nothing."""
    data = ce.run_all(ce.Runner(FakeProvider([remove_at(2)]), ce.Budget(), work), [CASE])
    run = data["cases"]["t-remove-2"]["runs"][0]
    assert run["code_built"] is False and run["proposal"] is not None


def test_the_offer_wrapper_answers_and_raises_as_offer_and_is_put_back(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint.assistant import dialogue_only  # noqa: PLC0415

    answer = object()

    def offer(turn: Any, reader: Any) -> Any:
        if turn == "raise":
            raise ValueError("offer's own")
        return answer if turn else turn

    monkeypatch.setattr(dialogue_only, "offer", offer)
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    with runner.session():
        assert dialogue_only.offer is not offer
        assert dialogue_only.offer(0, None) == 0 and runner.built is False
        with pytest.raises(ValueError, match="offer's own"):
            dialogue_only.offer("raise", None)
        assert dialogue_only.offer(1, None) is answer and runner.built is True
        assert dialogue_only.offer(0, None) == 0 and runner.built is True  # once true, true
    assert dialogue_only.offer is offer


def _fake_follow_ups(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    def parse_values(reply: Any, named: Any) -> Any:
        if reply == "raise":
            raise ValueError("values' own")
        return {"captions": False, "transition": "cut"} if isinstance(reply, dict) else None

    def parse_more(reply: Any) -> Any:
        if reply == "raise":
            raise ValueError("more's own")
        more = reply.get("more") if isinstance(reply, dict) else None
        return more if isinstance(more, bool) else None

    monkeypatch.setattr(intent_reader, "parse_values", parse_values, raising=False)
    monkeypatch.setattr(intent_reader, "parse_more", parse_more, raising=False)
    return parse_values, parse_more


def test_the_values_wrapper_notes_names_given_and_parsed_and_is_put_back(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A follow-up values answer is noted with the names, the cut reply and the result."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    parse_values, _ = _fake_follow_ups(monkeypatch)
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    reply = {"values": {"captions": "off", "transition": "x" * 30, 3: "no"}}
    named = ["captions", "transition", 7, "n" * 30]
    with runner.session():
        assert intent_reader.parse_values is not parse_values
        found = intent_reader.parse_values(reply, named)
        assert found == {"captions": False, "transition": "cut"}
    assert intent_reader.parse_values is parse_values
    assert runner.follows == [
        {
            "kind": "values",
            "named": ["captions", "transition", "n" * 20],
            "given": {"captions": "off", "transition": "x" * 20},
            "parsed": {"captions": False, "transition": "cut"},
        }
    ]


def test_the_values_wrapper_answers_and_raises_as_the_function_does(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No dict: ``given`` None; no ``values`` key: the reply; the function's error is its own."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    _fake_follow_ups(monkeypatch)
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    with runner.session():
        assert intent_reader.parse_values("not a dict", ["captions"]) is None
        assert intent_reader.parse_values({"other": 1}, ["captions"]) == {
            "captions": False,
            "transition": "cut",
        }
        with pytest.raises(ValueError, match="values' own"):
            intent_reader.parse_values("raise", ["captions"])
    assert [f["given"] for f in runner.follows] == [None, {"other": 1}]
    assert runner.follows[0]["parsed"] is None


@pytest.mark.parametrize(
    ("reply", "given", "parsed"),
    [({"more": True}, True, True), ({"more": False}, False, False), ({"more": "yes"}, "str", None)],
)
def test_the_more_wrapper_notes_the_answer_and_returns_the_result(
    work: Path, monkeypatch: pytest.MonkeyPatch, reply: Any, given: Any, parsed: Any
) -> None:
    """A ``more`` answer of true, false or a non-bool is noted and parsed as the function does."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    _fake_follow_ups(monkeypatch)
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    with runner.session():
        assert intent_reader.parse_more(reply) is parsed
        assert intent_reader.parse_more("not a dict") is None
        with pytest.raises(ValueError, match="more's own"):
            intent_reader.parse_more("raise")
    assert runner.follows == [
        {"kind": "more", "given": given, "parsed": parsed},
        {"kind": "more", "given": None, "parsed": None},
    ]


def test_a_tree_without_the_follow_up_functions_patches_nothing_and_records_none(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older tree with neither function: nothing is patched, ``follow_ups`` is empty."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    for name in ("parse_values", "parse_more"):
        monkeypatch.delattr(intent_reader, name, raising=False)
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    with runner.session():
        assert not hasattr(intent_reader, "parse_values")
        assert not hasattr(intent_reader, "parse_more")
    assert not hasattr(intent_reader, "parse_values")
    data = ce.run_all(ce.Runner(FakeProvider([remove_at(2)]), ce.Budget(), work), [CASE])
    assert data["cases"]["t-remove-2"]["runs"][0]["follow_ups"] == []


def test_a_run_records_the_follow_ups_of_its_turn_only(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A note made before a turn is not in its run's ``follow_ups``."""
    _fake_follow_ups(monkeypatch)
    runner = ce.Runner(FakeProvider([remove_at(2)] * 2), ce.Budget(), work)
    runner.follows.append({"kind": "more", "given": True, "parsed": True})
    data = ce.run_all(runner, [CASE, {**CASE, "id": "t-next"}])
    assert [data["cases"][k]["runs"][0]["follow_ups"] for k in ("t-remove-2", "t-next")] == [[], []]


def test_the_values_wrapper_takes_a_function_of_the_reply_alone(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the wrapper required names and raised on a ``parse_values(reply)`` (#2290)."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    def parse_values(reply: Any) -> Any:
        return {k: v == "on" for k, v in reply.items() if v != "none"}

    monkeypatch.setattr(intent_reader, "parse_values", parse_values, raising=False)
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    reply = {"captions": "off", "vertical": "on", "loudnorm": "none"}  # no "values" key
    with runner.session():
        assert intent_reader.parse_values(reply) == {"captions": False, "vertical": True}
        with pytest.raises(TypeError):
            intent_reader.parse_values(reply, ["captions"])  # the function's own error
    assert runner.follows == [
        {
            "kind": "values",
            "given": {"captions": "off", "vertical": "on", "loudnorm": "none"},
            "parsed": {"captions": False, "vertical": True},
        }
    ]


def test_the_values_wrapper_notes_names_given_by_keyword_and_none_for_none(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``named=`` is noted like a second argument; a ``named`` of None leaves the key out."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    _fake_follow_ups(monkeypatch)
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    with runner.session():
        intent_reader.parse_values({"values": {}}, named=["captions"])
        intent_reader.parse_values({"values": {}}, named=None)
    assert [f.get("named", "absent") for f in runner.follows] == [["captions"], "absent"]


def test_a_run_records_a_follow_up_answered_in_its_turn(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer parsed while the turn runs is in that run's ``follow_ups``."""
    from cutpoint.assistant import dialogue_only, intent_reader  # noqa: PLC0415

    _fake_follow_ups(monkeypatch)
    monkeypatch.setattr(
        dialogue_only, "offer", lambda turn, reader: intent_reader.parse_more({"more": False})
    )
    data = ce.run_all(ce.Runner(FakeProvider([remove_at(2)]), ce.Budget(), work), [CASE])
    assert data["cases"]["t-remove-2"]["runs"][0]["follow_ups"] == [
        {"kind": "more", "given": False, "parsed": False}
    ]


def test_a_follow_up_note_that_fails_changes_no_answer(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A note that raises (names that are no sequence, a reply that cannot be searched) is
    dropped: the function's answer is returned and nothing is noted."""
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    class Unsearchable(dict[str, Any]):
        def __contains__(self, key: object) -> bool:
            raise RuntimeError("no lookup")

    _fake_follow_ups(monkeypatch)
    runner = ce.Runner(FakeProvider([]), ce.Budget(), work)
    with runner.session():
        assert intent_reader.parse_values({"values": {}}, 5) == {
            "captions": False,
            "transition": "cut",
        }
        assert intent_reader.parse_more(Unsearchable(more=True)) is True
    assert runner.follows == []


def test_an_at_least_length_is_auto_filled_into_the_window_not_far_past_it(work: Path) -> None:
    """The ``in-length-at-least`` case with a model that proposes ``fit_to`` 120: the clips
    have too little room, so Auto-fill adds moments, up to 15% over the length and not past
    it (88.6 s became 166 s), and the fit line that said it fell short is gone (#1782)."""
    case = next(c for c in ce.load_cases() if c["id"] == "in-length-at-least")
    fit = call("propose_edit", summary="Made it longer", ops=[{"op": "fit_to", "seconds": 120}])
    data = ce.run_all(ce.Runner(FakeProvider([fit] * 3), ce.Budget(), work), [case])
    run = data["cases"]["in-length-at-least"]["runs"][0]
    assert data["cases"]["in-length-at-least"]["verdict"] == "pass", run.get("failed")
    assert 120.0 <= run["after_length"] <= 138.0
    proposal = run["proposal"]
    assert proposal["auto"]["reached"] and proposal["auto"]["added"]
    assert "Fit the edit to " not in proposal["summary"]


# -- the range and shorten ops on a fixture: the eval's cases, replayed without a model --------
REPLAYS = [
    ("sc-cut-range", {"op": "cut_range", "edit_from": 60, "edit_to": 90}),
    ("sc-keep-range", {"op": "keep_range", "edit_from": 120, "edit_to": 180}),
    ("tr-cut-2-min-from-intro", {"op": "cut_range", "edit_from": 0, "edit_to": 120}),
    ("tr-cut-2-min-from-intro", {"op": "shorten", "seconds": 120, "from": "start"}),
    ("tr-de-shorten-intro", {"op": "shorten", "seconds": 30, "from": "start"}),
    ("tr-trim-first-5-min", {"op": "shorten", "seconds": 300, "from": "start"}),
    ("tr-cut-30s-off-end", {"op": "shorten", "seconds": 30, "from": "end"}),
    ("tr-trim-last-minute", {"op": "shorten", "seconds": 60, "from": "end"}),
    ("tr-trim-30-seconds", {"op": "shorten", "seconds": 30}),
    # the exact cut of the words the case names (the find_words hit, in edit seconds): the
    # clip is split at the words and keeps its planned lead and tail (#1464)
    (
        "sc-cut-words-in-tail",
        {"op": "cut_range", "edit_from": 24.25, "edit_to": 25.81, "exact": True},
    ),
    (
        "sc-cut-words-in-lead",
        {"op": "cut_range", "edit_from": 178.82, "edit_to": 180.18, "exact": True},
    ),
    ("sc-shorten-every-clip", {"op": "shorten", "seconds": 2, "from": "each"}),
]
AMOUNT = re.compile(r"(?:; | by )([\d.]+) s(?: cut| kept| in all| \(|,)")
SPAN = re.compile(r"^(?:Cut|Kept) (\d+):([\d.]+)\u2013(\d+):([\d.]+) ")
CLAUSE = re.compile(r"\(([\d.]+) s (more|less), ")


def staged(
    work: Path, cid: str, durations: dict[str, float]
) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]], ops.Durations]:
    """The fixture of case ``cid`` staged in ``work``: its project folder, its sequence's rows,
    the candidates as the UI shows them and its :class:`ops.Durations`. Call it, and plan,
    inside ``ce.fixture_stubs(durations)``; it fills ``durations``."""
    from cutpoint.moments import moments_view  # noqa: PLC0415

    case = next(c for c in ce.load_cases() if c["id"] == cid)
    p = ce.stage_fixture(case["fixture"], work, durations=durations)
    hl = json.loads((p / "highlights.json").read_text("utf-8"))
    view = moments_view(hl)["candidates"]
    by_cli = {c["cli_id"]: c for c in view}
    keys = ("id", "source", "start", "end", "label")
    seq = [
        {k: by_cli[i][k] for k in keys}
        for i in ce.sequence_of(case, ce.fixture_meta(case["fixture"]))
    ]
    d = ops.Durations({s["path"]: s["duration"] for s in hl["sources"]}, lambda _p: None)
    return p, seq, view, d


def test_a_shorten_from_the_end_of_14_clips_plans_within_its_ceiling(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F12: each candidate edge of a shorten plans the whole sequence, but a row whose range,
    limit and inputs are unchanged takes its tail from the planner's memo and each source its
    speech map; before the memo this op ran smart_tail 2139 times (35-45 s in a chat turn)."""
    from cutpoint import clips, planning  # noqa: PLC0415
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    calls = {"plan_edges": 0, "smart_tail": 0, "build_speech_map": 0}

    def counted(module: Any, name: str) -> None:
        real = getattr(module, name)

        def wrapped(*a: Any, **kw: Any) -> Any:
            calls[name] += 1
            return real(*a, **kw)

        monkeypatch.setattr(module, name, wrapped)

    counted(ai_edges, "plan_edges")
    counted(clips, "smart_tail")
    counted(planning.boundaries, "build_speech_map")
    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, view, d = staged(work, "tr-trim-30-seconds", durations)
        planner = ai_edges.EdgePlanner(p, remap_source)
        planner.plan(seq)  # the sequence as the chat turn starts: planned once
        calls.update(dict.fromkeys(calls, 0))
        op = {"op": "shorten", "seconds": 30, "from": "end"}
        out = ops.apply_ops(seq, [op], view, d, planner=planner)
    assert out.error is None and len(seq) == 14
    assert calls["plan_edges"] <= 200, calls  # 162: one per candidate edge and settle step
    assert calls["smart_tail"] <= calls["plan_edges"] + len(seq), calls  # the changed row only
    assert calls["build_speech_map"] == 0, calls  # one source, its map from the first plan


def test_an_even_shorten_of_14_clips_reads_its_plan_inputs_once_per_op(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1769: an even shorten plans the sequence more than once (over a hundred times before
    it chose its cuts by menus), and each plan stamped every source file and resolved the
    events' HUD presets again, cache hits included (about 1.6 s of a 14-clip shorten, 7.5 s of
    a fit_to). Within an op the planner reads them once; the next op, and a plan outside an
    op, read them again."""
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    calls = {"source_inputs": 0, "stamp": 0, "plan": 0}

    def counted(module: Any, name: str, key: str) -> None:
        real = getattr(module, name)

        def wrapped(*a: Any, **kw: Any) -> Any:
            calls[key] += 1
            return real(*a, **kw)

        monkeypatch.setattr(module, name, wrapped)

    counted(ai_edges, "source_inputs", "source_inputs")
    counted(ai_edges.EdgePlanner, "_stamp", "stamp")  # then highlights.json and events.json
    counted(ai_edges.EdgePlanner, "explain", "plan")
    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, view, d = staged(work, "tr-trim-30-seconds", durations)
        planner = ai_edges.EdgePlanner(p, remap_source)
        planner.plan(seq)
        calls.update(dict.fromkeys(calls, 0))
        out = ops.apply_ops(seq, [{"op": "shorten", "seconds": 30}], view, d, planner=planner)
        assert out.error is None and len(seq) == 14
        assert calls["plan"] > 1 and calls["source_inputs"] == calls["stamp"] == 1, calls
        calls.update(dict.fromkeys(calls, 0))
        both = [{"op": "shorten", "seconds": 10}, {"op": "shorten", "seconds": 10}]
        assert ops.apply_ops(seq, both, view, d, planner=planner).error is None
        assert calls["source_inputs"] == calls["stamp"] == 2, calls  # once per op
        planner.plan(seq)
        assert calls["source_inputs"] == calls["stamp"] == 3, calls  # outside an op: each plan


@pytest.mark.parametrize("cid", ["tr-trim-30-seconds", "tr-cut-30s-off-end"])
@pytest.mark.parametrize("seed", range(2))
def test_a_plan_with_the_memo_is_the_plan_without_it(work: Path, cid: str, seed: int) -> None:
    """Over seeded sequences of the fixture's rows (moved edges, dropped and swapped rows), as
    the shorten and range ops make them, a planner with its memo plans and explains every
    sequence as a new planner (an empty memo) does."""
    import random  # noqa: PLC0415

    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    rng = random.Random(seed)
    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, _view, _d = staged(work, cid, durations)
        cached = ai_edges.EdgePlanner(p, remap_source)

        def bare(rows: list[dict[str, Any]]) -> Any:  # a new planner: an empty memo each time
            return ai_edges.EdgePlanner(p, remap_source).explain(rows)

        rows = [dict(r) for r in seq]
        for _ in range(8):
            i = rng.randrange(len(rows))
            r = rows[i]
            move = rng.choice(["start", "end", "both", "drop", "swap"])
            if move in ("start", "both"):
                r["start"] = round(min(r["end"] - 1, r["start"] + rng.uniform(-2, 6)), 2)
            if move in ("end", "both"):
                r["end"] = round(max(r["start"] + 1, r["end"] + rng.uniform(-6, 2)), 2)
            if move == "drop" and len(rows) > 2:
                rows.pop(i)
            if move == "swap" and i + 1 < len(rows):
                rows[i], rows[i + 1] = rows[i + 1], rows[i]
            assert cached.explain(rows) == bare(rows), (move, i)
        assert cached.explain(seq) == bare(seq)  # back to the start: from the memo


def test_one_row_plans_keep_out_of_the_sequences_plans(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1391: the chat plans each moment it lists alone, up to 200 a turn; they have their own
    cache, so they push neither the sequence's plan nor each other out turn after turn."""
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, view, _d = staged(work, "tr-trim-30-seconds", durations)
        planner = ai_edges.EdgePlanner(p, remap_source)
        planner.plan(seq)
        keys = ("id", "source", "start", "end", "label")
        alone = [[{k: c[k] for k in keys}] for c in view]
        alone += [[{**r[0], "id": f"{r[0]['id']}-{n}"}] for n in range(4) for r in alone[:16]]
        assert ai_edges.MAX_CACHED < len(alone) <= ai_edges.MAX_ALONE
        for rows in alone:
            planner.plan(rows)
        calls = []
        monkeypatch.setattr(ai_edges, "plan_edges", lambda *a, **kw: calls.append(a))
        assert planner.plan(seq) and calls == []  # the sequence's plan is still kept
        for rows in alone:  # the next turn lists them again: all kept
            planner.plan(rows)
        assert calls == []


def test_cold_one_row_plans_group_the_events_once(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1391 R1: the speech pass takes the planner's grouped events, so 50 cold one-row plans
    read and group events.json at most once, and digest each source's events once."""
    from cutpoint import clips, planning  # noqa: PLC0415
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.events import tails  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    calls = {"load_events": 0, "group_events": 0, "digest": 0}

    def counted(module: Any, name: str) -> None:
        real = getattr(module, name)

        def wrapped(*a: Any, **kw: Any) -> Any:
            calls[name] += 1
            return real(*a, **kw)

        monkeypatch.setattr(module, name, wrapped)

    for module in (tails, planning, clips):
        counted(module, "load_events")
    counted(ai_edges, "group_events")
    counted(clips, "digest")
    counted(planning, "digest")
    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, _view, _d = staged(work, "tr-trim-30-seconds", durations)
        assert (p / "events.json").is_file()
        planner = ai_edges.EdgePlanner(p, remap_source)
        src = seq[0]["source"]
        rows = [
            {"id": f"r{i}", "source": src, "start": 30.0 + 40 * i, "end": 36.0 + 40 * i}
            for i in range(50)
        ]
        planned = [planner.plan([r]) for r in rows]
    assert any(e[r["id"]] != (r["start"], r["end"]) for e, r in zip(planned, rows, strict=True))
    assert calls["load_events"] == 0, calls
    assert calls["group_events"] <= 1, calls
    assert calls["digest"] <= 1, calls  # one source: its events digested once


def test_a_missing_source_is_probed_and_logged_once(
    work: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#1391 R2, R5: three moments of one missing source in a turn cost one probe, not one
    each; the next turn probes it again (nothing outlives the turn), and its WARNING is
    logged once while the file is unchanged."""
    from cutpoint.assistant import context  # noqa: PLC0415
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    durations: dict[str, float] = {}
    original_probe = ai_edges.probe
    with ce.fixture_stubs(durations):
        p, _seq, _view, _d = staged(work, "tr-trim-30-seconds", durations)
        probes: list[Path] = []
        real = ai_edges.probe

        def probe(path: Path) -> Any:
            probes.append(Path(path))
            return real(path)

        planner = ai_edges.EdgePlanner(p, remap_source)
        gone = str(work / "media" / "gone.mp4")
        cands = [
            {"id": f"g{i}", "source": gone, "start": 10.0 * i, "end": 10.0 * i + 5, "score": 50}
            for i in range(3)
        ]
        with ce.patched((ai_edges, "probe", probe)):  # put back before fixture_stubs' own
            for _turn in range(2):
                table = context.MomentTable(cands, [])
                table.plan_rows = planner.plan
                table.source_failed = planner.unreadable
                assert [table.row(c["id"])["len"] for c in cands] == [5.0, 5.0, 5.0]
    warned = [r for r in caplog.records if "could not read" in r.getMessage()]
    assert len(probes) == 2 and len(warned) == 1, (probes, warned)  # 1 probe a turn
    # no fake probe outlives the test (it broke later tests in the same worker)
    assert ai_edges.probe is original_probe


def test_moments_not_in_the_sequence_show_the_length_they_add(work: Path) -> None:
    """#1391, the hosted eval's tr-control-30s-longer run: the model added five moments it
    read as about 31 s, raw, and the edit grew 60.3 s. The table it sees now gives each the
    length it exports as, planned alone with the real EdgePlanner: the two short ones near
    19.5 and 18.3 s, not 6.0. A moment with no clip next to it adds just that; two picks back
    to back before a sequence clip (h009, h003, then h017) show more than they add together,
    since alone each tail runs on into the next."""
    from cutpoint.moments import moments_view  # noqa: PLC0415

    picks = ["h005", "h009", "h003", "h001", "h010"]
    case = next(c for c in ce.load_cases() if c["id"] == "tr-control-30s-longer")
    runner: Any = None
    shown: dict[str, dict[str, Any]] = {}

    def add_five(messages: list[dict[str, Any]]) -> Any:
        hl = json.loads((runner.staged["podcast_talk"] / "highlights.json").read_text("utf-8"))
        by_cli = {c["cli_id"]: c for c in moments_view(hl)["candidates"]}
        text = messages[1]["content"]
        block = text.split("<<<DATA moments>>>", 1)[1].split("<<<END DATA>>>", 1)[0]
        for row in (json.loads(x) for x in block.splitlines() if x.startswith("{")):
            for cli in picks:
                c = by_cli[cli]
                if (row["start"], row["end"]) == (round(c["start"], 1), round(c["end"], 1)):
                    shown[cli] = {**row, "raw": round(c["end"] - c["start"], 1)}
        add = [{"op": "add", "id": shown[cli]["id"]} for cli in picks if cli in shown]
        return call("propose_edit", summary="Added five moments", ops=add)

    fake = FakeProvider([add_five])
    fake.context_tokens = 128000  # a hosted model: the moments are listed up front
    runner = ce.Runner(fake, ce.Budget(), work)
    run = ce.run_all(runner, [case])["cases"][case["id"]]["runs"][0]
    assert sorted(shown) == sorted(picks), shown
    assert [shown[c]["seq"] for c in picks] == [None] * 5  # none in the sequence yet
    raw = {c: shown[c]["raw"] for c in picks}
    lens = {c: shown[c]["len"] for c in picks}
    assert raw["h005"] == raw["h010"] == 6.0 and sum(raw.values()) < 32, raw  # read as 31 s
    assert lens["h005"] == pytest.approx(19.5, abs=0.3), lens
    assert lens["h010"] == pytest.approx(18.3, abs=0.3), lens
    delta = run["after_length"] - run["before_length"]
    assert delta == pytest.approx(60.3, abs=0.5), run["after_length"]
    placed = {c: round(e - s, 1) for c, (s, e) in run["after_edges"].items()}
    for cli in ("h005", "h001", "h010"):  # no clip next to it: alone is what it adds
        assert lens[cli] == pytest.approx(placed[cli], abs=0.1), (cli, lens, placed)
    for cli in ("h009", "h003"):  # back to back: placed, each stops where the next starts
        assert lens[cli] > placed[cli], (cli, lens, placed)
    assert sum(lens.values()) > delta > sum(raw.values())  # 82.3 > 60.3 > 31.0


def test_30_s_longer_fits_the_planned_length_plus_30_and_auto_fill_tops_it_up(work: Path) -> None:
    """#1787, tr-control-30s-longer: code reads "30 s longer" and asks for about the planned
    length plus 30 s (249.5 + 30), so the model does no sums. Its fit_to finds little room in the
    clips; Auto-fill adds moments up to the length, and the case passes."""
    case = next(c for c in ce.load_cases() if c["id"] == "tr-control-30s-longer")
    asked: list[float] = []

    def fit(messages: list[dict[str, Any]]) -> Any:
        text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
        rule = re.search(r'The user asks for about ([\d.]+) s: use \{"op": "fit_to"', text)
        assert rule, "no fit rule in the request"
        asked.append(float(rule[1]))
        return call("propose_edit", summary="Fitted", ops=[{"op": "fit_to", "seconds": asked[0]}])

    fake = FakeProvider([fit])
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work), [case])
    run = data["cases"][case["id"]]["runs"][0]
    assert asked == [pytest.approx(run["before_length"] + 30, abs=0.05)], (asked, run)
    assert run["before_length"] == pytest.approx(249.5, abs=0.05)
    assert run["proposal"].get("auto"), run["proposal"]  # Auto-fill added the rest
    assert run["passed"], run["checks"]


def test_30_s_longer_still_passes_with_add_ops(work: Path) -> None:
    """#1787: adding moments by hand stays a valid answer to "make it 30 s longer"."""
    case = next(c for c in ce.load_cases() if c["id"] == "tr-control-30s-longer")

    def add(messages: list[dict[str, Any]]) -> Any:
        text = messages[1]["content"]
        block = text.split("<<<DATA moments>>>", 1)[1].split("<<<END DATA>>>", 1)[0]
        rows = [json.loads(x) for x in block.splitlines() if x.startswith("{")]
        picks, total = [], 0.0
        for row in rows:  # moments not in the sequence, up to about 30 s
            if row.get("seq") is None and total + row["len"] <= 35:
                picks.append({"op": "add", "id": row["id"]})
                total += row["len"]
            if total >= 25:
                break
        return call("propose_edit", summary="Added moments", ops=picks)

    fake = FakeProvider([add])
    fake.context_tokens = 128000  # the moments are listed up front
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work), [case])
    run = data["cases"][case["id"]]["runs"][0]
    assert [op["op"] for op in run["proposal"]["ops"]][:1] == ["add"], run["proposal"]
    assert run["passed"], (run["checks"], run["after_length"] - run["before_length"])


def _trimmed_fixture(tmp_path: Path, mid: str, start: float) -> Path:
    """A copy of the podcast_talk fixture whose moment ``mid`` was trimmed to start at
    ``start`` for an ad before it (``min_start``, as the ads rule marks it)."""
    fixtures = tmp_path / "fixtures"
    shutil.copytree(ce.FIXTURES / "podcast_talk", fixtures / "podcast_talk")
    path = fixtures / "podcast_talk" / "highlights.json"
    hl = json.loads(path.read_text("utf-8"))
    c = next(c for c in hl["candidates"] if c["id"] == mid)
    c.update(
        ad_status="trimmed",
        ad_trimmed_from={"start": c["start"], "end": c["end"]},
        start=start,
        min_start=start,
        duration=round(c["end"] - start, 2),
    )
    path.write_text(json.dumps(hl), "utf-8")
    return fixtures


def _add_with_times(start: float, end: float):
    """A model that adds the moment listed at ``start`` with ``start`` and ``end`` as times."""

    def add(messages: list[dict[str, Any]]) -> Any:
        text = messages[1]["content"]
        block = text.split("<<<DATA moments>>>", 1)[1].split("<<<END DATA>>>", 1)[0]
        rows = [json.loads(x) for x in block.splitlines() if x.startswith("{")]
        row = next(r for r in rows if r["start"] == start)
        op = {"op": "add", "id": row["id"], "start": start, "end": end}
        return call("propose_edit", summary="Added it", ops=[op])

    return add


@pytest.mark.parametrize("bound", [True, False])
def test_starts_from_fails_an_add_with_times_only_when_the_export_starts_in_the_ad(
    work: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bound: bool
) -> None:
    """#1862: an add given a trimmed moment's times saves a start in the ad, planned at the trim."""
    from cutpoint.assistant import edges  # noqa: PLC0415

    if not bound:  # the export before the trim's bounds held the row: as saved
        monkeypatch.setattr(edges, "ad_bounds", lambda _row, _by_id: {})
    fixtures = _trimmed_fixture(tmp_path, "h004", 2110.7)
    case = {
        "id": "t-add-trimmed",
        "group": "talk",
        "fixture": "podcast_talk",
        "sequence": ["h007", "h015"],
        "message": "add the fan questions",
        "expect": {"outcome": "proposal", "starts_from": {"h004": 2110.7, "h002": 9999.0}},
    }
    assert ce.validate_case(case, fixtures) == []
    fake = FakeProvider([_add_with_times(2110.7, 2160.06)])
    fake.context_tokens = 128000  # the moments are listed up front
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work, fixtures=fixtures), [case])
    run = data["cases"]["t-add-trimmed"]["runs"][0]
    row = next(r for r in run["after"] if r["id"] == "h004")
    assert row["start"] < 2110.7 - ce.BOUND_EPS, row  # moved out of a dialogue stretch, into the ad
    planned = run["after_edges"]["h004"][0]
    if bound:
        assert planned == pytest.approx(2110.7) and run["passed"], run["checks"]
    else:
        assert planned == row["start"]  # h002, not in the edit, never fails
        assert run["checks"]["starts_from"] == f"h004 starts at {planned:.2f}, before 2110.7"


@pytest.mark.parametrize("seconds", [3, 4, 6])
def test_shorten_each_leaves_no_sticky_end_inside_an_event(work: Path, seconds: int) -> None:
    """#1488: a cut edge is sticky, so an end the snap left deep in an event and its reaction
    would cut through it (the export's event tail used to keep it whole): such an end moves
    out of the event, or is not cut."""
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, view, d = staged(work, "sc-shorten-every-clip", durations)
        planner = ai_edges.EdgePlanner(p, remap_source)
        op = {"op": "shorten", "seconds": seconds, "from": "each"}
        out = ops.apply_ops(seq, [op], view, d, planner=planner)
        assert out.error is None, out.error
        events = [(s, e) for r in seq for s, e, k in planner.protected(r["source"]) if k == "event"]
    ends = [r["end"] for r in out.after if r.get("sticky_end")]
    assert ends
    assert not [t for t in ends for s, e in events if s + 0.05 < t < e - 0.05], (ends, events)


@pytest.mark.parametrize(
    "op",
    [{"from": "each", "seconds": n} for n in (2, 3, 4, 6)]
    + [{"from": "evenly", "seconds": n} for n in (10, 20, 30)],
)
def test_shorten_leaves_no_edge_inside_a_dialogue_stretch_or_event(
    work: Path, op: dict[str, Any]
) -> None:
    """#1692: a start (or end) the snap left deep in a dialogue stretch or event moves back to
    the span's edge, so the clip keeps it whole; no edge a shorten moves lies inside one."""
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, view, d = staged(work, "sc-shorten-every-clip", durations)
        planner = ai_edges.EdgePlanner(p, remap_source)
        out = ops.apply_ops(seq, [{"op": "shorten", **op}], view, d, planner=planner)
        assert out.error is None, out.error
        spans = {
            r["source"]: [(s, e) for s, e, k in planner.protected(r["source"]) if k != "utterance"]
            for r in seq
        }
    was = {r["id"]: r for r in seq}
    moved = [
        (r["source"], r[side])
        for r in out.after
        for side in ("start", "end")
        if r.get(f"sticky_{side}") and abs(r[side] - was[r["id"]][side]) > 1e-6
    ]
    assert any(t for _src, t in moved)
    inside = [(t, s, e) for src, t in moved for s, e in spans[src] if s + 0.05 < t < e - 0.05]
    assert not inside, (inside, out.adjustments)


@pytest.mark.parametrize(("cid", "op"), REPLAYS)
def test_range_and_shorten_ops_land_in_the_eval_band(
    work: Path, cid: str, op: dict[str, Any]
) -> None:
    """The natural op for the case's prompt (#1367 and #1354 PR B benches), through
    ``apply_ops`` with the real EdgePlanner on the fixture: the planned length lands in the
    case's band, the clips changed lie where the case wants them, and the line's numbers are
    the planned ones: its amount within 0.1 s, its range and "(N s more|less" adding up to it.
    The news fixture is a panel whose speech runs on for 50 s and more."""
    from cutpoint.assistant import amounts  # noqa: PLC0415
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    case = next(c for c in ce.load_cases() if c["id"] == cid)
    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, view, d = staged(work, cid, durations)
        planner = ai_edges.EdgePlanner(p, remap_source)
        src = seq[0]["source"]
        if case["fixture"] == "news_commentary":
            assert max(e - s for s, e, k in planner.protected(src) if k == "utterance") > 50
        out = ops.apply_ops(seq, [op], view, d, planner=planner)
        assert out.error is None, out.error
        before_edges, after_edges = planner.plan(seq), planner.plan(out.after)
        before = ai_edges.length(seq, before_edges)
        after = ai_edges.length(out.after, after_edges)
    line = out.adjustments[0]
    expect = case["expect"]
    if "length_delta" in expect:
        assert ce._in_range(after - before, expect["length_delta"]), (after - before, line)
    else:
        assert ce._in_range(after, expect["length_after"]), (after, line)
    if "changes_within" in expect:
        run = {"before": seq, "before_edges": before_edges, "before_length": before}
        run |= {"after": out.after, "after_edges": after_edges}
        assert ce.check_changes_within(expect["changes_within"], run) is None, line
    # the line's amount is the planned one
    kept = op["op"] == "keep_range"
    assert float(AMOUNT.search(line)[1]) == pytest.approx(
        after if kept else before - after, abs=0.1
    )
    if op["op"] == "shorten":
        asked = op["seconds"] * (len(seq) if op.get("from") == "each" else 1)
        got = before - after
    else:
        asked = op["edit_to"] - op["edit_from"]
        got = after if kept else before - after
        span = SPAN.match(line)
        stated = int(span[3]) * 60 + float(span[4]) - int(span[1]) * 60 - float(span[2])
        clause = CLAUSE.search(line)
        shift = float(clause[1]) * (1 if clause[2] == "more" else -1) if clause else 0.0
        assert stated + shift == pytest.approx(
            float(AMOUNT.search(line)[1]), abs=0.5 - 0.45 * bool(clause)
        )
    # 2 s of slack for a range: around 60-90 this fixture's speech pass only allows a cut of
    # 27.95 or 31.57 s (it moves every clip start between 92.4 and 96.1 to 91.21 or 94.83)
    slack = max(2.0, amounts.tolerance(asked)) if op["op"] != "shorten" else None
    if slack is not None:
        assert got == pytest.approx(asked, abs=slack), line
    if op["op"] == "shorten" and op.get("from") in ("start", "end"):
        # its first edge only: the closest of its pauses, past the amount by RANGE_SNAP_S at most
        bound = max(amounts.tolerance(asked), amounts.RANGE_SNAP_S)
        assert got == pytest.approx(asked, abs=bound), line
        other = "end" if op["from"] == "start" else "start"
        was = {r["id"]: r for r in seq}
        assert [r[other] for r in out.after] == pytest.approx(
            [was[r["id"]][other] for r in out.after], abs=1e-3
        ), line
    elif op["op"] == "shorten" and op.get("from") != "each":  # the whole edit gives the amount
        assert got == pytest.approx(asked, abs=amounts.tolerance(asked)), line
    if abs(got - asked) > amounts.tolerance(asked):
        assert " of the " in line and " s asked" in line, line


def test_unchanged_names_the_moments_whose_range_moved_or_went() -> None:
    out = outcome(["h001", "h003"])
    assert ce.check_unchanged(["h001", "h003"], out) is None
    assert ce.check_unchanged(["h002"], out) == "['h002'] changed"
    assert ce.check_unchanged(["h001"], outcome(None)) == "no proposal"


@pytest.mark.parametrize("cid", ["sc-tighten-it", "sc-tighten-dead-air", "sc-tighten-clip-3"])
def test_a_tighten_op_lands_in_the_eval_band(work: Path, cid: str) -> None:
    """The op the tighten cases (#1386) want, through ``apply_ops`` with the real EdgePlanner on
    the fixture: no clip removed, the planned length in the case's band, the clips not named
    unchanged and no exported edge of a piece inside a word."""
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    case = next(c for c in ce.load_cases() if c["id"] == cid)
    expect = case["expect"]
    durations: dict[str, float] = {}
    with ce.fixture_stubs(durations):
        p, seq, view, d = staged(work, cid, durations)
        planner = ai_edges.EdgePlanner(p, remap_source)
        cli = {c["id"]: c["cli_id"] for c in view}
        real = {v: k for k, v in cli.items()}
        named = [real[i] for i in ce.sequence_of(case, ce.fixture_meta(case["fixture"]))]
        keep = set(expect.get("unchanged", []))
        op: dict[str, Any] = {"op": "tighten"}
        if keep:
            op["ids"] = [r for r in named if cli[r] not in keep]
        out = ops.apply_ops(seq, [op], view, d, planner=planner)
        assert out.error is None, out.error
        before_edges, after_edges = planner.plan(seq), planner.plan(out.after)
        words = list(planner.words(seq[0]["source"]))
    before = ai_edges.length(seq, before_edges)
    after = ai_edges.length(out.after, after_edges)
    run = {
        "before": [{**r, "id": cli.get(r["id"], r["id"])} for r in seq],
        "after": [{**r, "id": cli.get(r["id"], r["id"])} for r in out.after],
    }
    assert ce._in_range(after - before, expect["length_delta"]), (after - before, out.adjustments)
    assert ce.check_removed_count(expect["removed_count"], run) is None
    if keep:
        assert ce.check_unchanged(sorted(keep), run) is None
    for r in out.after:
        for t in after_edges[r["id"]]:
            assert not any(w["start"] + 0.02 < t < w["end"] - 0.02 for w in words), (r, t)


# -- send-backs: recorded per run, and switched off with --without --------------------------------
def _length_case() -> dict[str, Any]:
    return next(c for c in ce.load_cases() if c["id"] == "in-length-at-least")


COLOR = [{"op": "color", "mode": "underwater"}]


def _vertical():
    """A proposal that is short of the length asked and whose summary says an export change it
    does not make: two send-backs at once (``fit_to``, ``summary``)."""
    return call("propose_edit", summary="Made it vertical.", ops=COLOR)


def _keys(run: dict[str, Any]) -> list[str]:
    return [b["key"] for b in run["send_backs"]]


def test_a_send_back_is_recorded_with_its_key_and_the_ops_sent_back(work: Path) -> None:
    fit = call("propose_edit", summary="Made it longer", ops=[{"op": "fit_to", "seconds": 120}])
    runner = ce.Runner(FakeProvider([_vertical(), fit]), ce.Budget(), work)
    data = ce.run_all(runner, [_length_case()])
    run = data["cases"]["in-length-at-least"]["runs"][0]
    assert run["send_backs"] == [
        {"key": "fit_to", "ops": COLOR},
        {"key": "summary", "ops": COLOR},
    ]
    assert data["summary"]["send_backs"] == {
        "runs": 1,
        "keys": {"fit_to": {"runs": 1, "times": 1}, "summary": {"runs": 1, "times": 1}},
    }


def test_without_switches_a_send_back_off_for_the_run(work: Path) -> None:
    from cutpoint.assistant import proposing  # noqa: PLC0415

    runner = ce.Runner(FakeProvider([_vertical()] * 3), ce.Budget(), work, without=["summary"])
    data = ce.run_all(runner, [_length_case()])
    run = data["cases"]["in-length-at-least"]["runs"][0]
    assert _keys(run) == ["fit_to"]  # the other check still fires
    assert "summary" not in data["summary"]["send_backs"]["keys"]
    assert not proposing.SEND_BACK_OFF  # put back after the run
    assert proposing.SEND_BACK_SEEN is None


def test_without_takes_several_keys(work: Path) -> None:
    runner = ce.Runner(
        FakeProvider([_vertical()] * 3), ce.Budget(), work, without=["fit_to", "summary"]
    )
    data = ce.run_all(runner, [_length_case()])
    run = data["cases"]["in-length-at-least"]["runs"][0]
    assert run["send_backs"] == []
    assert run["proposal"]["ops"][0]["op"] == "color"  # went through at once


def test_count_send_backs_counts_runs_and_times_and_skips_skipped_runs() -> None:
    runs = [
        {"status": "done", "send_backs": [{"key": "a", "ops": []}, {"key": "a", "ops": []}]},
        {"status": "done", "send_backs": [{"key": "b", "ops": []}]},
        {"status": "done"},
        {"status": "skipped"},
    ]
    assert ce.count_send_backs(runs) == {
        "runs": 3,
        "keys": {"a": {"runs": 1, "times": 2}, "b": {"runs": 1, "times": 1}},
    }


def test_every_send_back_key_is_one_a_check_names() -> None:
    from cutpoint.assistant import proposing  # noqa: PLC0415

    source = Path(proposing.__file__).read_text("utf-8")
    fired = set(re.findall(r'_fires\("(\w+)"', source))
    # a repair's key is told once code's repair applies (Proposing._repaired), not by _fires
    repaired = {k for k in proposing.REPAIRS if re.search(rf'return\s*\(?\s*"{k}"', source)}
    assert repaired == set(proposing.REPAIRS)
    assert fired | repaired == set(proposing.SEND_BACKS)


def test_main_refuses_an_unknown_without_key(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        ce.main(["--local", "--work", str(work), "--without", "nope"])
    assert "unknown nope" in capsys.readouterr().err


def test_the_report_says_how_often_each_send_back_fired(capsys: pytest.CaptureFixture[str]) -> None:
    runs = [{"status": "done", "send_backs": [{"key": "fit_to", "ops": []}]}, {"status": "done"}]
    summary = {
        "groups": {},
        "overall": {"passed": 0, "runs": 0, "rate": None},
        "flaky": [],
        "xfail": 0,
        "xpass": [],
        "skipped": [],
        "median_wall_s": None,
        "slowest": {"case": "", "wall_s": 0.0},
        "requests": 0,
        "send_backs": ce.count_send_backs(runs),
    }
    ce.print_report("t", {"summary": summary, "cases": {}})
    assert "send-backs, runs of 2: fit_to 1 (50.0%)" in capsys.readouterr().out


def test_a_send_back_from_another_turns_thread_is_not_recorded(work: Path) -> None:
    """A timed-out turn's thread may still be in propose_edit when the next case runs: only the
    send-backs of the turn being played (its thread is ``assistant-<id>``) are kept."""
    stray = _vertical()
    runner = ce.Runner(FakeProvider([stray] * 3), ce.Budget(), work)
    import threading  # noqa: PLC0415

    real = runner.note_send_back
    done: list[str] = []

    def late(key: str, ops: list[Any]) -> None:
        if not done:  # the old turn reports once, during the new one
            done.append(key)
            old = threading.Thread(
                target=lambda: real("longer", [{"op": "sort"}]), name="assistant-old"
            )
            old.start()
            old.join()
        real(key, ops)

    runner.note_send_back = late  # type: ignore[method-assign]
    data = ce.run_all(runner, [_length_case()])
    run = data["cases"]["in-length-at-least"]["runs"][0]
    assert "longer" not in _keys(run)
    assert "fit_to" in _keys(run)
