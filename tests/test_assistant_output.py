"""AI Chat's ``set_output`` op (#1385): the Export panel's Vertical 9:16, Burn in captions,
Normalize loudness, Video transition, Smart tails and Speech-aware cuts. The op's checks, its
CLI flags, the summary checks, the turn-only rule, a proposal planned with the timing it sets,
and Apply, Revert and the stale re-apply through the routes.

The model is the scripted ``FakeProvider``; the planner a stand-in whose smart tails add 2 s.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from assistant_helpers import CANDS, SEQ, FakeProvider, call, durations, project, run
from cutpoint import cli
from cutpoint.assistant import edges, intent, intent_reader, ops, prompting, proposing, session
from cutpoint.assistant.providers import Reply
from test_assistant_cut_range import trims

OUT = {"op": "set_output"}


def apply(*op: dict[str, Any]) -> ops.Outcome:
    return ops.apply_ops([dict(s) for s in SEQ], list(op), CANDS, durations())


# -- the op ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"vertical": True},
        {"captions": False},
        {"loudnorm": True},
        {"transition": "fade"},
        {"transition": "cut"},
        {"smart_tail": False},
        {"speech_aware": True},
        {"vertical": True, "captions": True, "transition": "fade", "smart_tail": False},
    ],
)
def test_a_set_output_op_gives_its_fields_and_changes_no_row(fields: dict) -> None:
    out = apply({**OUT, **fields})
    assert out.error is None, out.error
    assert out.output == fields and out.color is None
    assert out.after == SEQ and all(not r["changes"] for r in out.diff)


@pytest.mark.parametrize(
    ("op", "why"),
    [
        (
            OUT,
            "op 1 (set_output): give at least one of vertical, captions, loudnorm, transition, "
            "smart_tail, speech_aware",
        ),
        (
            {**OUT, "format": "otio"},
            "op 1 (set_output): format is not an output setting; one of "
            "vertical, captions, loudnorm, transition, smart_tail, speech_aware",
        ),
        ({**OUT, "caption_model": "small"}, "caption_model is not an output setting"),
        ({**OUT, "vertical": "true"}, "op 1 (set_output): vertical must be true or false"),
        ({**OUT, "smart_tail": 0}, "smart_tail must be true or false"),
        ({**OUT, "transition": "crossfade"}, "op 1 (set_output): transition must be cut or fade"),
        ({**OUT, "transition": True}, "transition must be cut or fade"),
    ],
)
def test_a_bad_set_output_op_is_refused_naming_the_allowed_set(op: dict, why: str) -> None:
    out = apply(op)
    assert out.after is None and out.output is None and why in (out.error or ""), out.error


def test_one_set_output_op_per_proposal_and_it_goes_with_row_ops() -> None:
    twice = apply({**OUT, "vertical": True}, {**OUT, "captions": True})
    assert "op 2 (set_output): only one set_output op in a proposal" in (twice.error or "")
    both = apply({"op": "remove", "id": "c3"}, {**OUT, "captions": True})
    assert both.error is None and both.output == {"captions": True}
    assert [r["changes"] for r in both.diff if r["id"] == "c3"] == [["removed"]]
    assert apply({"op": "remove", "id": "c1"}, {**OUT, "captions": True}).output is None


# -- the CLI flags, parsed with the real parsers -----------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"vertical": True, "captions": True, "loudnorm": True, "transition": "fade"},
        {"vertical": False, "captions": False, "loudnorm": False, "transition": "cut"},
        {"smart_tail": False, "speech_aware": False},
        {"smart_tail": True, "speech_aware": True, "vertical": True},
    ],
)
def test_output_flags_are_the_assemble_flags_of_the_fields(fields: dict) -> None:
    flags = ops.output_flags(fields)
    a = cli.build_parser().parse_args(["assemble", "p", "--sequence", *flags])
    for k, v in fields.items():
        assert getattr(a, k) == v, (k, flags)


def test_output_flags_of_the_clips_fields_parse_on_clips_too() -> None:
    fields = {"vertical": True, "smart_tail": False, "speech_aware": True}
    a = cli.build_parser().parse_args(["clips", "p", "--sequence", *ops.output_flags(fields)])
    assert (a.vertical, a.smart_tail, a.speech_aware) == (True, False, True)
    assert ops.output_flags({}) == []


# -- counts and summaries ----------------------------------------------------------------------


def test_change_counts_name_the_settings() -> None:
    fields = {"vertical": True, "transition": "fade", "smart_tail": False}
    assert ops.change_counts([], None, fields) == "vertical on, transition fade, smart tails off"
    rows = [{"changes": ["added"]}]
    assert ops.change_counts(rows, {"mode": "auto"}, {"captions": True}) == (
        "1 added, color auto, captions on"
    )


@pytest.mark.parametrize(
    "summary",
    [
        "Added captions.",
        "Added burned-in captions and fade transitions.",
        "Removed the loudness normalization.",
        "Dropped the smart tails so the clips end where they are cut.",
    ],
)
def test_a_setting_claimed_with_a_set_output_op_is_no_clip_claim(summary: str) -> None:
    fields = {"captions": True, "transition": "fade", "loudnorm": False, "smart_tail": False}
    assert ops.summary_gap(summary, [], None, fields) is None


@pytest.mark.parametrize(
    ("summary", "rows", "output", "gap"),
    [
        # footage and a setting kept claim no export change (review of #1414)
        ("Added the steep vertical section", [{"changes": ["added"]}], None, None),
        ("Removed the intro; captions stay off", [{"changes": ["removed"]}], None, None),
        # a clip claim next to a setting is still a clip claim
        ("Removed 2 clips with captions", [], {"captions": True}, "removed"),
        ("Added a fade transition and the dog clip", [], {"transition": "fade"}, "added"),
        ("Added captions and the dog clip", [], {"captions": True}, "added"),
        ("Added captions with m3", [], {"captions": True}, "added"),
        # ... but not next to another setting (review of #1414, R7)
        (
            "Added burned-in captions and a fade transition",
            [],
            {"captions": True, "transition": "fade"},
            None,
        ),
        (
            "Added captions and a fade between the clips",
            [],
            {"captions": True, "transition": "fade"},
            None,
        ),
        ("Added captions with the 9:16 crop", [], {"captions": True, "vertical": True}, None),
        ("Made it vertical", [], None, "changed an export setting"),
    ],
)
def test_summary_claims_read_the_format_not_the_footage(
    summary: str, rows: list, output: dict | None, gap: str | None
) -> None:
    said = ops.summary_gap(summary, rows, None, output)
    assert (said is None) if gap is None else f"says it {gap}," in (said or ""), said


def test_a_setting_claimed_without_a_set_output_op_is_a_false_claim() -> None:
    gap = ops.summary_gap("Made it vertical with captions.", [], None, None)
    assert gap is not None and "changed an export setting" in gap
    # narrow words: these claim no export setting
    moved = [{"changes": ["moved"]}]
    assert ops.summary_gap("Moved the crash for a smoother transition.", moved) is None
    assert ops.summary_gap("Kept the vertical wall.", []) is None
    # a clip named with the setting still claims the clip
    assert ops.summary_gap("Added captions. Added the laugh.", [], None, {"captions": True})


# -- a turn ------------------------------------------------------------------------------------


def test_an_output_only_proposal_is_a_proposal_whose_summary_is_kept() -> None:
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Added burned-in captions and made it vertical.",
                ops=[{**OUT, "captions": True, "vertical": True}],
            )
        ]
    )
    turn = run(fake, "make it vertical with captions")
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert prop["output"] == {"captions": True, "vertical": True}
    assert prop["summary"] == "Added burned-in captions and made it vertical."
    assert prop["after"] == SEQ and "timing_after" not in prop and "length_before" not in prop
    assert "captions on" in turn.record()["reply"]


def test_a_summary_claiming_a_setting_its_ops_do_not_set_gets_the_true_one() -> None:
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Made it vertical.",
                ops=[{"op": "move", "id": "m3", "to": 1}],
            )
        ]
    )
    prop = run(fake, "move the crash first").events[-1]
    assert prop["kind"] == "proposal"
    assert prop["summary"] == "Made it vertical. (Changes: 1 moved; 24 s in all.)"  # #1478


BACK = "The user did not ask to change the export settings: leave set_output out, or keep it only if the message asks for it."
MOVE = {"op": "move", "id": "m3", "to": 1}


def _proposals(*ops_lists: list) -> list:
    return [call("propose_edit", summary="Moved the crash first.", ops=o) for o in ops_lists]


@pytest.mark.parametrize(
    ("text", "sets"),
    [
        ("move the crash first", {"vertical": True}),
        # #2007 F1: the English words read no setting here; with no reading, code cannot tell
        (
            "bitte den Crash zuerst, im Hochformat mit Untertiteln",
            {"vertical": True, "captions": True},
        ),
        ("move the crash first and make it look good on phones", {"vertical": True}),
    ],
)
def test_with_no_reading_a_set_output_nobody_asked_for_is_sent_back_once_then_kept(
    text: str, sets: dict
) -> None:
    fake = FakeProvider(_proposals([MOVE, {**OUT, **sets}], [MOVE, {**OUT, **sets}]))
    turn = run(fake, text)
    rejected = [e for e in turn.events if e["kind"] == "rejected"]
    assert [e["text"] for e in rejected] == [BACK]
    assert len(fake.requests) == 2
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and prop["output"] == sets, prop
    assert "Left out" not in prop["summary"]


def test_with_no_reading_an_export_only_proposal_is_kept_within_two_requests() -> None:
    """#2007 F1: "bitte im Hochformat" asks vertical in words the English rules do not read."""
    sets = [{**OUT, "vertical": True}]
    fake = FakeProvider(_proposals(sets, sets, sets))
    turn = run(fake, "bitte im Hochformat")
    assert len(fake.requests) == 2
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and prop["output"] == {"vertical": True}, prop


def test_a_proposal_sent_back_for_length_and_the_export_is_never_offered_later() -> None:
    long_add = {"op": "add", "id": "m1", "start": 0, "end": 30}
    plain = {"op": "add", "id": "m1"}
    fake = FakeProvider(
        _proposals([long_add, {**OUT, "vertical": True}], [plain], [plain], [plain])
    )
    turn = run(fake, "build about 4 minutes")
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and not prop.get("output"), prop
    assert BACK in fake.requests[1]["messages"][-1]["content"]


def test_a_proposal_without_set_output_is_not_sent_back_for_the_export() -> None:
    turn = run(FakeProvider(_proposals([MOVE])), "move the crash first")
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    assert turn.events[-1]["kind"] == "proposal"


def test_a_set_output_the_message_asked_for_is_not_sent_back() -> None:
    sets = {**OUT, "captions": True}
    turn = run(FakeProvider(_proposals([MOVE, sets])), "move the crash first and add captions")
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    assert turn.events[-1]["output"] == {"captions": True}


# -- the fields the message did not name (#1821) ----------------------------------------------


def test_fields_the_message_did_not_name_are_left_out_with_a_line() -> None:
    sets = {**OUT, "vertical": True, "loudnorm": True, "smart_tail": True}
    fake = FakeProvider([call("propose_edit", summary="Made it vertical.", ops=[sets])])
    turn = run(fake, "export vertical, 60 s")
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert prop["output"] == {"vertical": True}
    assert [o for o in prop["ops"] if o.get("op") == "set_output"] == [{**OUT, "vertical": True}]
    assert (
        "Left out loudness normalization and Smart tails: you didn't ask to change them."
        in prop["summary"]
    )
    assert "left_out" not in prop
    assert "timing_after" not in prop  # planned without the smart tails left out


def test_the_out_with_length_case_keeps_only_vertical_and_captions() -> None:
    extra = {"loudnorm": True, "smart_tail": True, "speech_aware": True, "transition": "fade"}
    sets = {**OUT, "vertical": True, "captions": True, **extra}
    fake = FakeProvider([call("propose_edit", summary="Vertical with subtitles.", ops=[sets])])
    prop = run(fake, "60 second vertical version with subtitles").events[-1]
    assert prop["kind"] == "proposal", prop
    assert prop["output"] == {"vertical": True, "captions": True}
    assert (
        "Left out loudness normalization, Smart tails, Speech-aware cuts and the transition: you "
        "didn't ask to change them." in prop["summary"]
    )


@pytest.mark.parametrize(
    ("text", "sets"),
    [
        ("turn on smart tails", {"smart_tail": True}),
        ("turn off smart tails and cut it to 60 s", {"smart_tail": False}),
        ("60 second vertical version with subtitles", {"vertical": True, "captions": True}),
        ("use fade transitions between the clips", {"transition": "fade"}),
        ("don't normalize the loudness", {"loudnorm": False}),
        (
            "vertical with captions, normalize the loudness, fade transitions, smart tails "
            "and speech-aware cuts",
            {
                "vertical": True,
                "captions": True,
                "loudnorm": True,
                "transition": "fade",
                "smart_tail": True,
                "speech_aware": True,
            },
        ),
    ],
)
def test_the_fields_the_message_names_are_kept(text: str, sets: dict) -> None:
    fake = FakeProvider([call("propose_edit", summary="Done.", ops=[{**OUT, **sets}])])
    turn = run(fake, text)
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert prop["output"] == sets
    assert "Left out" not in prop["summary"]


def test_a_set_output_of_only_fields_not_named_is_dropped() -> None:
    sets = {**OUT, "loudnorm": True}
    fake = FakeProvider([call("propose_edit", summary="Moved it.", ops=[MOVE, sets])])
    turn = run(fake, "move the crash first and make it vertical")
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert "output" not in prop
    assert [o["op"] for o in prop["ops"]] == ["move"]
    assert "Left out loudness normalization: you didn't ask to change it." in prop["summary"]


def test_a_proposal_left_with_no_op_is_refused_saying_why() -> None:
    fake = FakeProvider(
        [
            call("propose_edit", summary="Done.", ops=[{**OUT, "loudnorm": True}]),
            call("propose_edit", summary="Done.", ops=[{**OUT, "vertical": True}]),
        ]
    )
    turn = run(fake, "make it vertical")
    why = (
        "the proposal only changed export settings the user did not ask for (loudness "
        "normalization); propose only what was asked"
    )
    assert why in fake.requests[1]["messages"][-1]["content"]
    assert [e["text"] for e in turn.events if e["kind"] == "rejected"] == [why]
    assert turn.events[-1]["output"] == {"vertical": True}


def test_a_proposal_left_with_no_op_twice_is_shown_not_sent_back_again() -> None:
    """#2007: sent back once; the second is no change, with the model's as the suggestion."""
    loud = call("propose_edit", summary="Done.", ops=[{**OUT, "loudnorm": True}])
    fake = FakeProvider([loud, loud, loud])
    turn = run(fake, "make it vertical")
    assert len(fake.requests) == 2
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and prop["ops"] == [] and not prop.get("output"), prop
    assert prop["summary"] == "Left out loudness normalization: you didn't ask to change it."
    (sug,) = prop["suggestions"]
    assert sug["summary"] == proposing.AS_PROPOSED and sug["output"] == {"loudnorm": True}


@pytest.mark.parametrize(
    ("extra", "note"),
    [
        ({"loudnorm": True}, "set_output's loudnorm left out: the user did not ask to change it"),
        (
            {"loudnorm": True, "transition": "fade"},
            "set_output's loudnorm, transition left out: the user did not ask to change them",
        ),
    ],
)
def test_a_refused_proposal_tells_the_model_what_was_left_out(extra: dict, note: str) -> None:
    # already in the sequence, with times of its own (a trim, maybe): refused, not repaired
    again = {"op": "add", "id": "m2", "start": 41.0}
    fake = FakeProvider(
        [
            call("propose_edit", summary="Done.", ops=[again, {**OUT, "vertical": True, **extra}]),
            call("propose_edit", summary="Done.", ops=[{**OUT, "vertical": True}]),
        ]
    )
    run(fake, "make it vertical")
    back = fake.requests[1]["messages"][-1]["content"]
    assert "already in the sequence" in back and note in back


def test_a_suggestion_keeps_the_fields_the_message_did_not_name() -> None:
    sug = {"label": "Vertical", "ops": [MOVE, {**OUT, "vertical": True, "loudnorm": True}]}
    fake = FakeProvider([call("propose_edit", summary="Moved it.", ops=[MOVE], suggestions=[sug])])
    prop = run(fake, "move the crash first, or make it vertical").events[-1]
    assert prop["kind"] == "proposal", prop
    (shown,) = prop["suggestions"]
    assert shown["output"] == {"vertical": True, "loudnorm": True} and "left_out" not in shown


def test_a_turn_that_asks_no_setting_still_gets_the_1385_send_back() -> None:
    sets = {**OUT, "vertical": True, "loudnorm": True}
    fake = FakeProvider(_proposals([MOVE, sets], [MOVE, sets]))
    turn = run(fake, "move the loud crash first")  # "loud" names no setting asked
    assert [e["text"] for e in turn.events if e["kind"] == "rejected"] == [BACK]
    assert turn.events[-1]["output"] == {"vertical": True, "loudnorm": True}  # nothing dropped


@pytest.mark.parametrize(
    "text",
    [
        "export it for tiktok",  # a platform: the settings are the model's
        "vertical, and use the best export settings",
        "mach es vertikal mit Untertiteln",  # another language: no field read
        "vertical, mit Untertiteln und Lautheit",  # in part another language
        "vertical, sous-titres avec le son",
        "vertical con subtítulos",
        "vertical, Untertitel für alle",  # only a letter outside ASCII says so
        "yes, and make it vertical",  # an earlier turn's settings
        "vertical, plus what you suggested",
        "vertical, as you mentioned",
        "make it vertical, same as before",
        "ok, vertical like last time",
        "sure, vertical",
        "vertical with the settings you recommended",
        "vertical, as proposed",
    ],
)
def test_nothing_is_left_out_where_the_words_leave_the_settings_open(text: str) -> None:
    sets = {"vertical": True, "captions": True, "loudnorm": True}
    turn = session.Turn(FakeProvider([]), project(), text)
    turn.intent = replace(turn.intent, output=True)  # as the model reader would read it
    ops_ = [{**OUT, **sets}]
    assert turn._asked_output(ops_) == (ops_, [])


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("make it vertical", "vertical"),
        ("9:16 please", "vertical"),
        ("in portrait", "vertical"),
        ("back to landscape", "vertical"),
        ("horizontal again", "vertical"),
        ("add captions", "captions"),
        ("burn in subtitles", "captions"),
        ("no subs", "captions"),
        ("captioned", "captions"),
        ("normalize the audio", "loudnorm"),
        ("normalise it", "loudnorm"),
        ("even out the volume", "loudnorm"),
        ("make the loudness even", "loudnorm"),
        ("fade transitions", "transition"),
        ("crossfade the clips", "transition"),
        ("cross-fade between them", "transition"),
        ("dissolve between clips", "transition"),
        ("hard cuts only", "transition"),
        ("fades between", "transition"),
        ("turn on smart tails", "smart_tail"),
        ("smart-tails off", "smart_tail"),
        ("smarttail on", "smart_tail"),
        ("let the clips ring out", "smart_tail"),
        ("speech-aware cuts", "speech_aware"),
        ("speech aware on", "speech_aware"),
        ("don't cut people off mid-sentence", "speech_aware"),
        ("don't cut them off", "speech_aware"),
    ],
)
def test_each_field_is_read_from_its_words(text: str, field: str) -> None:
    assert field in (intent.output_fields(text) or ())


@pytest.mark.parametrize(
    "text",
    [
        "make it a reel with captions",
        "9x16 with subtitles",
        "9 by 16 with subtitles",
        "9\u00d716 with subtitles",
        "for stories with subtitles",
        "tall format with captions",
        "mobile format with captions",
        "phone format with captions",
        "turn on captions",  # vertical never left out, named or not
        "make it vertical",  # nor captions
    ],
)
def test_vertical_and_captions_are_never_left_out(text: str) -> None:
    turn = session.Turn(FakeProvider([]), project(), text)
    turn.intent = replace(turn.intent, output=True)
    ops_ = [{**OUT, "vertical": True, "captions": True}]
    assert turn._asked_output(ops_) == (ops_, [])


class _Reads:
    """An intent reader that reads every message as the reply ``fields``; ``settings``, the
    names of the settings read, each read on and every other none (these turns use only the
    names)."""

    def __init__(self, **fields: Any) -> None:
        self.fields = fields

    def read(self, text: str, cancelled: Any = None) -> intent.Intent | None:
        reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, **self.fields}
        on = dict.fromkeys(self.fields.get("settings", ()), "on")
        reply["settings"] = {**intent_reader.EMPTY["settings"], **on}
        return intent_reader.parse(reply)


def _read_turn(text: str, settings: list[str], sets: dict) -> dict:
    fake = FakeProvider([call("propose_edit", summary="Done.", ops=[{**OUT, **sets}])])
    reader = _Reads(output=True, edit=True, settings=settings)
    turn = session.Turn(fake, project(), text, reader=reader)
    turn.start()
    assert turn.done.wait(10)
    return turn.events[-1]


def _read_turn_of(
    text: str, proposals: list, proj: session.Project | None = None, **fields: Any
) -> tuple[session.Turn, FakeProvider]:
    fake = FakeProvider(proposals)
    reader = _Reads(**{"edit": True, **fields})
    turn = session.Turn(fake, proj or project(), text, reader=reader)
    turn.start()
    assert turn.done.wait(10)
    return turn, fake


@pytest.mark.parametrize(
    "text",
    [
        "move the crash first and make it look good on phones",
        "bitte den Crash zuerst, im Hochformat",  # only the reading names it
    ],
)
def test_a_setting_the_reading_names_is_kept_on_a_turn_that_asks_no_export(text: str) -> None:
    """#2007 F1: the reader reads vertical where its output flag and the English words do not."""
    sets = {**OUT, "vertical": True}
    turn, fake = _read_turn_of(
        text,
        _proposals([MOVE, sets], [MOVE, sets]),
        settings=["vertical"],
    )
    assert len(fake.requests) == 1  # one proposal (the reader is no request here)
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and prop["output"] == {"vertical": True}, prop
    assert "Left out" not in prop["summary"]
    assert not [e for e in turn.events if e["kind"] == "rejected"]


def test_a_setting_the_reading_does_not_name_is_left_out_and_offered_as_proposed() -> None:
    sets = {**OUT, "vertical": True}
    turn, fake = _read_turn_of(
        "move the crash first", _proposals([MOVE, sets], [MOVE, sets]), settings=[]
    )
    assert len(fake.requests) == 1
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and not prop.get("output"), prop
    assert [o["op"] for o in prop["ops"]] == ["move"]
    assert "Left out vertical 9:16: you didn't ask to change it." in prop["summary"]
    first = prop["suggestions"][0]
    assert first["summary"] == proposing.AS_PROPOSED
    assert first["output"] == {"vertical": True}
    assert [o["op"] for o in first["ops"]] == ["move", "set_output"]
    assert "left_out" not in first and "proposed" not in prop


def test_an_export_only_proposal_on_a_turn_that_asks_an_edit_is_sent_back_once() -> None:
    """#2007 F3: the model may have missed the edit asked; asked once, then shown as no change."""
    sets = [{**OUT, "vertical": True}]
    turn, fake = _read_turn_of("bitte", _proposals(sets, sets, sets), settings=[])
    assert len(fake.requests) == 2  # sent back once (the reader is no request here)
    assert "propose only what was asked" in fake.requests[1]["messages"][-1]["content"]
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and prop["ops"] == [] and not prop.get("output"), prop
    (sug,) = prop["suggestions"]
    assert sug["summary"] == proposing.AS_PROPOSED and sug["output"] == {"vertical": True}


def test_an_export_only_proposal_the_reading_does_not_ask_is_shown_never_sent_back() -> None:
    sets = [{**OUT, "vertical": True}]
    turn, fake = _read_turn_of("bitte", _proposals(sets, sets, sets), settings=[], edit=False)
    assert len(fake.requests) == 1  # one proposal (the reader is no request here)
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and prop["ops"] == [] and not prop.get("output"), prop
    assert prop["summary"] == "Left out vertical 9:16: you didn't ask to change it."
    assert all(not row["changes"] for row in prop["diff"])
    (sug,) = prop["suggestions"]
    assert sug["summary"] == proposing.AS_PROPOSED and sug["output"] == {"vertical": True}


def test_an_export_only_proposal_sent_back_is_offered_when_the_model_then_only_talks() -> None:
    """#2007 F5: the model's proposal stays available: kept when sent back, offered at the end."""
    sets = [{**OUT, "vertical": True}]
    said = Reply("Done.", [], {"role": "assistant", "content": "Done."})
    turn, fake = _read_turn_of("bitte", [*_proposals(sets), said, said, said], settings=[])
    assert "propose only what was asked" in fake.requests[1]["messages"][-1]["content"]
    (prop,) = [e for e in turn.events if e["kind"] == "proposal"]
    assert prop["ops"] == [] and not prop.get("output"), prop
    assert prop["summary"] == "Left out vertical 9:16: you didn't ask to change it."
    (sug,) = prop["suggestions"]
    assert sug["summary"] == proposing.AS_PROPOSED and sug["output"] == {"vertical": True}
    assert not [e for e in turn.events if e["kind"] == "reply"]
    assert turn._left_out_pending is None


def test_a_later_proposal_does_not_also_get_the_export_only_one_sent_back() -> None:
    sets = [{**OUT, "vertical": True}]
    turn, fake = _read_turn_of("bitte", _proposals(sets, [MOVE]), settings=[])
    assert len(fake.requests) == 2
    (prop,) = [e for e in turn.events if e["kind"] == "proposal"]
    assert [o["op"] for o in prop["ops"]] == ["move"], prop
    assert not [s for s in prop["suggestions"] if s["summary"] == proposing.AS_PROPOSED]
    assert turn._left_out_pending is None


def test_the_export_only_send_back_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proposing, "SEND_BACK_OFF", frozenset({"export_only"}))
    sets = [{**OUT, "vertical": True}]
    turn, fake = _read_turn_of("bitte", _proposals(sets, sets, sets), settings=[])
    assert len(fake.requests) == 1
    assert turn.events[-1]["kind"] == "proposal" and turn.events[-1]["ops"] == []


def test_an_export_only_proposal_with_a_range_kept_read_in_full_gets_code_s_keep_range() -> None:
    """#2007 F3: sent back once, the model's second export-only proposal makes way for the
    keep_range code builds from the reading, the model's own its suggestion."""
    from test_assistant_fit_to import _keep_world  # noqa: PLC0415 (it imports this module)

    sets = [{**OUT, "vertical": True}]
    turn, fake = _read_turn_of(
        "behalte nur 0:30 bis 1:00",
        _proposals(sets, sets, sets),
        proj=_keep_world(),
        settings=[],
        range_action="keep",
        range_from=30,
        range_to=60,
    )
    assert len(fake.requests) == 2
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", prop
    assert prop["ops"] == [{"op": "keep_range", "edit_from": 30.0, "edit_to": 60.0}]
    assert prop["summary"].startswith(proposing.KEPT_LINE)
    (sug,) = prop["suggestions"]
    assert sug["summary"] == proposing.AS_PROPOSED and sug["output"] == {"vertical": True}


def test_a_proposal_sent_back_for_its_answer_keeps_the_model_s_as_a_suggestion() -> None:
    """#2007 F2: the turn ends with a text reply; the proposal offered keeps the model's own,
    with the setting left out of it, as its suggestion."""
    said = Reply("Yes, c2 jumps.", [], {"role": "assistant", "content": "Yes, c2 jumps."})
    turn, fake = _read_turn_of(
        "do any clips have a jump in them? and reorder it so it flows better",
        [*_proposals([MOVE, {**OUT, "vertical": True}]), said, said],
        settings=[],
    )
    assert any("answer" in json.dumps(r["messages"][-1]) for r in fake.requests[1:])
    prop = [e for e in turn.events if e["kind"] == "proposal"][-1]
    assert [o["op"] for o in prop["ops"]] == ["move"] and not prop.get("output"), prop
    (sug,) = prop["suggestions"]
    assert sug["summary"] == proposing.AS_PROPOSED and sug["output"] == {"vertical": True}
    assert [o["op"] for o in sug["ops"]] == ["move", "set_output"]


def test_the_closest_proposal_sent_back_for_its_length_keeps_the_model_s_as_a_suggestion() -> None:
    """#2007 F2: sent back for its length, then text replies: the closest is offered with the
    model's own, with the setting left out of it, as its suggestion."""
    said = Reply("Done.", [], {"role": "assistant", "content": "Done."})
    add = {"op": "add", "id": "m1", "start": 10, "end": 20}
    turn, _fake = _read_turn_of(
        "make it 240 s and reorder",
        [*_proposals([add, MOVE, {**OUT, "vertical": True}]), *[said] * 4],
        settings=[],
        target_seconds=240,
    )
    prop = [e for e in turn.events if e["kind"] == "proposal"][-1]
    assert not prop.get("output"), prop
    (sug, *_rest) = prop["suggestions"]
    assert sug["summary"] == proposing.AS_PROPOSED and sug["output"] == {"vertical": True}
    assert [o["op"] for o in sug["ops"]] == ["add", "move", "set_output"]


def test_the_settings_the_reader_names_are_kept_and_the_others_left_out() -> None:
    """#1855: the English words name no setting in another language; the reader does."""
    text = "mach es hochkant mit Untertiteln"
    assert intent.output_fields(text) is None
    sets = {"vertical": True, "captions": True, "loudnorm": True}
    prop = _read_turn(text, ["vertical", "captions"], sets)
    assert prop["kind"] == "proposal", prop
    assert prop["output"] == {"vertical": True, "captions": True}
    assert "Left out loudness normalization: you didn't ask to change it." in prop["summary"]


@pytest.mark.parametrize("named", [[], ["vertical"]])
def test_a_platform_leaves_nothing_out_whatever_the_reader_names(named: list[str]) -> None:
    """A platform or the settings as a whole: the model's op stands, also when the reader names
    vertical for it (local qwen3.5:9b does for "for tiktok", 3 of 3)."""
    sets = {"vertical": True, "captions": True, "loudnorm": True}
    prop = _read_turn("export it for tiktok", named, sets)
    assert prop["kind"] == "proposal", prop
    assert prop["output"] == sets and "Left out" not in prop["summary"]


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("vertical, and level the sound", "loudnorm"),
        ("vertical, the sound is too quiet", "loudnorm"),
        ("vertical, balance the mix", "loudnorm"),
        ("vertical, even the levels out", "loudnorm"),
        ("vertical, -14 db", "loudnorm"),
        ("vertical, let shots finish", "smart_tail"),
        ("vertical, the clips end too early", "smart_tail"),
        ("vertical, they ended abruptly", "smart_tail"),
        ("vertical, natural endings", "smart_tail"),
        ("vertical, clips are cut short", "smart_tail"),
        ("vertical, not mid-laugh", "smart_tail"),
        ("vertical and smooth it out", "transition"),
        ("vertical, the cuts are abrupt", "transition"),
    ],
)
def test_the_wider_words_of_the_fields_that_can_be_left_out(text: str, field: str) -> None:
    assert field in (intent.output_fields(text) or ())


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("export vertical, 60 s", {"vertical"}),
        ("60 second vertical version with subtitles", {"vertical", "captions"}),
        ("make it a vertical reel with captions", {"vertical", "captions"}),
        ("turn off smart tails and cut it to 60 s", {"smart_tail"}),
        ("add the laugh", None),
        ("for youtube shorts with captions", None),
        ("make it a reel with captions", {"vertical", "captions"}),
        ("9 by 16 with subtitles", {"vertical", "captions"}),
        ("tall format with captions", {"vertical", "captions"}),
        ("mobile format with captions", {"vertical", "captions"}),
        ("phone format with captions", {"vertical", "captions"}),
        ("for stories with subtitles", {"vertical", "captions"}),
        ("the clip where we met, vertical", None),  # "met": Dutch to the reading; nothing left out
        ("vertical, keep the economy content", {"vertical"}),  # "con" and "com" whole words only
    ],
)
def test_output_fields_of_a_message(text: str, named: set | None) -> None:
    assert intent.output_fields(text) == (frozenset(named) if named is not None else None)


def rules(text: str, **kw: Any) -> str:
    turn = session.Turn(FakeProvider([]), project(), text, **kw)
    return turn._messages(False)[0]["content"]


@pytest.mark.parametrize(
    ("text", "ruled"),
    [
        ("make it vertical with captions", True),
        ("turn off smart tails and cut it to 60 s", True),
        ("what does burn in captions do?", False),  # advice: no rule
        ("add the laugh", False),
    ],
)
def test_the_output_rule_is_sent_only_on_a_turn_that_asks_for_a_setting(
    text: str, ruled: bool
) -> None:
    assert (prompting.OUTPUT_RULE in rules(text)) is ruled
    assert "set_output" in str(session.Turn(FakeProvider([]), project(), text)._tools())


# -- the timing it sets ------------------------------------------------------------------------


class TimedPlanner:
    """Stands in for a timed :class:`edges.EdgePlanner`: with smart tails on every end is 2 s
    later. Records the timing of each plan."""

    def __init__(self, timing: edges.Timing | None = None, log: list | None = None) -> None:
        self.timing = timing or edges.Timing()
        self.log = [] if log is None else log

    def timed(self, timing: edges.Timing) -> TimedPlanner:
        return TimedPlanner(timing, self.log)

    def plan(self, rows, **_kw):
        self.log.append(self.timing)
        extra = 2.0 if self.timing.smart_tail else 0.0
        return {r["id"]: (r["start"], r["end"] + extra) for r in rows}

    def unreadable(self, _source: str) -> bool:
        return False

    def phrase_end(self, _source: str, t: float) -> float:
        return t

    def sounds(self, _source=None):
        return []

    def protected(self, _source: str) -> list:
        return []

    def words(self, _source: str) -> list:
        return []


def timed_project() -> session.Project:
    p = project()
    p.edges = TimedPlanner()  # type: ignore[assignment]
    return p


def test_timing_with_output_flips_the_toggles_and_drops_what_the_panel_turns_off() -> None:
    opts = edges.ExportOptions(
        event_tails=True, tail_max=4.0, event_window=3.0, speech_max_lead=1.0, extend_end=2.0
    )
    t = edges.Timing(options=opts)
    off = t.with_output({"smart_tail": False, "speech_aware": False, "vertical": True})
    assert (off.smart_tail, off.speech_aware) == (False, False)
    assert off.options == edges.ExportOptions(extend_end=2.0)
    assert off.with_output({"smart_tail": True}).smart_tail is True
    # the page has one Smart edges box (#1467): either switch sets both, off when either is off
    assert (off.with_output({"smart_tail": True}).speech_aware) is True
    one = t.with_output({"smart_tail": False})
    assert (one.smart_tail, one.speech_aware) == (False, False)
    assert t.with_output({"smart_tail": True, "speech_aware": False}).smart_tail is False
    assert t.with_output({"captions": True}) == t
    # a toggle already off keeps what the page sends (Event tails in auto picks): no new plan
    already = edges.Timing(smart_tail=False, speech_aware=False, options=opts)
    assert already.with_output({"smart_tail": False, "speech_aware": False}) == already


def test_a_proposal_that_turns_smart_tails_off_is_planned_and_measured_without_them() -> None:
    """24 s raw, 30 s with smart tails: "make it 24 s" with smart tails off fits, so it is not
    sent back; the proposal keeps the timing it was made with and the one it applies."""
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Turned off smart tails.",
                ops=[{**OUT, "smart_tail": False}],
            )
        ]
    )
    turn = run(fake, "turn off smart tails and make it 24 s", proj=timed_project())
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert prop["length"] == 24.0 and prop["length_before"] == 30.0
    assert prop["timing"] == edges.Timing().to_json()
    assert prop["timing_after"]["smart_tail"] is False
    assert len(fake.requests) == 1  # not sent back for its length


def test_a_shorten_with_smart_tails_turned_off_cuts_the_seconds_of_the_new_timing() -> None:
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Smart tails off, 4 s shorter.",
                ops=[{**OUT, "smart_tail": False}, {"op": "shorten", "seconds": 4}],
            )
        ]
    )
    p = timed_project()
    prop = run(fake, "turn off smart tails and cut 4 s", proj=p).events[-1]
    assert prop["kind"] == "proposal", prop
    assert prop["length"] == pytest.approx(20.0, abs=0.6)  # 24 - 4, not 30 - 4
    assert prop["length_before"] == 30.0
    assert any(not t.smart_tail for t in p.edges.log)  # type: ignore[union-attr]


def test_a_set_output_without_timing_fields_plans_with_the_turns_timing() -> None:
    fake = FakeProvider(
        [call("propose_edit", summary="Vertical.", ops=[{**OUT, "vertical": True}])]
    )
    p = timed_project()
    prop = run(fake, "make it vertical", proj=p).events[-1]
    assert prop["length"] == 30.0 and "timing_after" not in prop
    assert all(t == edges.Timing() for t in p.edges.log)  # type: ignore[union-attr]


def test_a_cut_exactly_suggestion_keeps_the_set_output_op_unless_it_sets_the_timing() -> None:
    def trims_and(sets: dict[str, Any]):
        def reply(messages):
            ops_ = [*trims(1, 3)(messages).tool_calls[0].arguments["ops"], {**OUT, **sets}]
            return call("propose_edit", summary="Trimmed", ops=ops_)

        return reply

    turn = run(FakeProvider([trims_and({"captions": True})]), "turn on captions and trim 6 s")
    (own,) = turn.view()["events"][-1]["suggestions"]
    assert own["ops"] == [{"op": "shorten", "seconds": 6.0}, {**OUT, "captions": True}]
    assert own["output"] == {"captions": True}
    turn = run(FakeProvider([trims_and({"smart_tail": False})]), "no smart tails and trim 6 s")
    assert turn.view()["events"][-1]["suggestions"] == []  # 6 s of which timing: none


# -- routes ------------------------------------------------------------------------------------

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from test_assistant_routes import ask, use  # noqa: E402
from test_assistant_routes import proj as proj  # noqa: E402

BASE = "/api/projects/cli/assistant"
PAGE = {
    "vertical": False,
    "captions": False,
    "loudnorm": True,
    "transition": "cut",
    "smart_tail": True,
    "speech_aware": True,
}


def test_an_output_change_is_applied_recorded_and_reverted(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj
) -> None:
    p, seq, _ = proj
    sets = {"vertical": True, "captions": True}
    use(
        monkeypatch, FakeProvider([call("propose_edit", summary="Vertical", ops=[{**OUT, **sets}])])
    )
    prop = ask(ui_client, "make it vertical with captions", seq)["events"][0]
    assert prop["output"] == sets
    entry = ui_client.post(
        f"{BASE}/proposals/{prop['id']}/applied", json={"segments": seq, "output": PAGE}
    ).json()
    assert entry["output"] == {"before": PAGE, "after": {**PAGE, **sets}}
    assert entry["after"] == seq and all(not r["changes"] for r in entry["diff"])
    assert not (p / "ui" / "review.json").exists()

    # revert: the settings the change set, as they were, unless the page has them so already
    now = {**PAGE, **sets, "loudnorm": False}  # the user turned loudness off since
    rev = ui_client.post(
        f"{BASE}/history/{entry['id']}/revert", json={"segments": seq, "output": now}
    )
    assert rev.status_code == 200, rev.text
    assert rev.json()["output"] == {"vertical": False, "captions": False}
    same = ui_client.post(
        f"{BASE}/history/{entry['id']}/revert", json={"segments": seq, "output": PAGE}
    )
    assert same.status_code == 409 and "already as it was" in same.json()["detail"]
    done = ui_client.post(
        f"{BASE}/proposals/{rev.json()['id']}/applied",
        json={"segments": seq, "base_key": rev.json()["base_key"], "output": now},
    ).json()
    assert done["output"] == {"before": now, "after": {**now, "vertical": False, "captions": False}}


def test_the_page_output_is_checked_before_it_is_recorded(
    ui_client: TestClient, monkeypatch, proj
) -> None:
    _, seq, _ = proj
    use(
        monkeypatch,
        FakeProvider([call("propose_edit", summary="Fade", ops=[{**OUT, "transition": "fade"}])]),
    )
    prop = ask(ui_client, "use fade transitions", seq)["events"][0]
    url = f"{BASE}/proposals/{prop['id']}/applied"
    for junk in ("vertical", {"vertical": "yes", "transition": "wipe"}, 5, None):
        got = ui_client.post(url, json={"segments": seq, "output": junk}).json()
        assert got["output"] == {"before": None, "after": {"transition": "fade"}}
    mixed = ui_client.post(url, json={"segments": seq, "output": {"captions": True, "x": 1}}).json()
    assert mixed["output"]["before"] == {"captions": True}


def test_a_stale_output_only_proposal_applies_again_and_plans_with_the_timing_it_sets(
    ui_client: TestClient, monkeypatch, proj
) -> None:
    _, seq, _ids = proj
    use(
        monkeypatch,
        FakeProvider(
            [call("propose_edit", summary="Smart tails off", ops=[{**OUT, "smart_tail": False}])]
        ),
    )
    prop = ask(ui_client, "turn off smart tails", seq)["events"][0]
    asked: list[edges.Timing] = []
    real = edges.EdgePlanner.timed

    def timed(self, timing):
        asked.append(timing)
        return real(self, timing)

    monkeypatch.setattr(edges.EdgePlanner, "timed", timed)
    url = f"{BASE}/proposals/{prop['id']}/applied"
    moved = list(reversed(seq))  # the sequence changed since
    entry = ui_client.post(url, json={"segments": moved, "output": PAGE}).json()
    assert entry["rebased"] is True and entry["after"] == moved
    assert entry["output"]["after"]["smart_tail"] is False
    assert asked and asked[-1].smart_tail is False  # the ops planned as they will export
    assert entry["timing"]["smart_tail"] is True  # the page's timing when applied


def test_a_cut_whose_timing_the_user_already_set_as_its_op_applies_as_proposed(
    ui_client: TestClient, monkeypatch, proj
) -> None:
    """Smart edges turned off by hand before Apply of a proposal that turns Smart tails off and
    shortens: the timing after the op is the one it was planned with, so no "ask again". The
    page's one Smart edges box turns both off with the op (#1467)."""
    _, seq, _ids = proj
    sets = [{**OUT, "smart_tail": False}, {"op": "shorten", "seconds": 2}]
    use(monkeypatch, FakeProvider([call("propose_edit", summary="Shorter", ops=sets)]))
    prop = ask(ui_client, "turn off smart tails and cut 2 s", seq)["events"][0]
    assert prop["kind"] == "proposal", prop
    url = f"{BASE}/proposals/{prop['id']}/applied"
    body = {"segments": seq, "base_key": prop["base_key"], "output": PAGE}
    pad = ui_client.post(url, json={**body, "smart_tail": False, "extend_end": 2.0})
    assert pad.status_code == 409 and "ask again" in pad.json()["detail"]
    off = ui_client.post(url, json={**body, "smart_tail": False, "speech_aware": True})
    assert off.status_code == 200, off.text  # the op turns the one box off: both off
    assert off.json()["rebased"] is False and off.json()["after"] == prop["after"]
