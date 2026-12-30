"""The reader's two follow-up questions (#2278): the values of the export settings a themed pick's
message names, which code then sets itself, and whether a dialogue-only request asks for more,
which code builds only when it does not. The main reading is main's, byte for byte; each question
is asked on its own turns only, and any answer but a valid one leaves the turn as it was.

The new names are looked up when a test runs, so that each behaviour test fails on its own on a
tree without them."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest

import test_assistant_dialogue_only as dialogue
from assistant_helpers import SEQ, FakeProvider, durations
from cutpoint.assistant import best_talk, dialogue_only, intent, intent_reader, session
from cutpoint.assistant.intent_reader import IntentReader
from cutpoint.assistant.providers import Capabilities, Reply
from cutpoint.assistant.toolcalls import ToolCalls
from test_assistant_best_talk import PICK, edit, project
from test_assistant_reader_spy import _hash

THEMED = {"edit": True, "output": True, "subject": "their work", "subject_is": "talk"}
THEMED |= {"clips": "new"}
TEXT = [Reply("None is about that.", [], {}), Reply("Still none.", [], {})]
DONE = [Reply("Done.", [], {}) for _ in range(4)]
# the model's own settings, which a valid answer overrides
MODELS = edit({"op": "set_output", "vertical": False, "captions": True, "loudnorm": True})


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_the_main_reading_is_main_s_byte_for_byte() -> None:
    """Recorded from main (b985a006): the follow-ups add questions and change no reading."""
    assert _sha(intent_reader.PROMPT) == (
        "5d0418cfab93f0ce028804a73b306d5e22a3092e24fd2b89f71c14b06e760ceb"
    )
    assert _sha(intent_reader.JSON_ONLY) == (
        "743cae622be8fe4d79a2179ca0a50dbdf1d9091f52edff3e17498183a175fc12"
    )
    shape = [intent_reader.FIELDS, intent_reader.EMPTY, intent_reader.SCHEMA]
    assert _sha(json.dumps(shape, sort_keys=True)) == (
        "c623377e88970b42ce20cb87d08d3458f107821f8e0679561816752d363ac522"
    )
    assert intent_reader.INTENT_VERSION == 9


# -- a scripted reader: its model answers each question by the question's prompt -------------
class Script:
    """The answers of the reader's model: the main reading ``fields``, then ``values`` (the
    answer to the settings question, JSON text or an object), ``more`` and ``wants``; each
    request's question is kept in :attr:`asked`."""

    def __init__(self, fields: dict[str, Any], values: Any = None, more: Any = None) -> None:
        self.main = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, **fields}
        self.values, self.more, self.asked = values, more, []

    def __call__(self, messages: list[dict[str, Any]]) -> Reply:
        system = messages[0]["content"]
        for name, prompt, answer in (
            ("values", intent_reader.VALUES_PROMPT, self.values),
            ("more", intent_reader.MORE_PROMPT, self.more),
            ("one", intent_reader.ONE_PROMPT, {"wants": "several"}),
        ):
            if system.startswith(prompt):
                self.asked.append(name)
                if isinstance(answer, BaseException):
                    raise answer
                if callable(answer):
                    return answer()
                return Reply(answer if isinstance(answer, str) else json.dumps(answer), [], {})
        self.asked.append("main")
        return Reply(json.dumps(self.main), [], {})


def reader(script: Script, deadline: float | None = None) -> IntentReader:
    return IntentReader(FakeProvider([script] * 8), deadline)


def played(fake: FakeProvider, proj: session.Project, text: str, read: Any) -> session.Turn:
    fake.context_tokens = 50_000
    turn = session.Turn(fake, proj, text, reader=read)
    turn.start()
    assert turn.done.wait(10)
    return turn


def themed(tmp: Path, text: str, script: Script, chat: list[Reply] | None = None) -> Any:
    fake = FakeProvider([*TEXT, *PICK, *(chat or [MODELS]), *DONE])
    return fake, played(fake, project(tmp, segments=SEQ), text, reader(script))


def proposal(turn: session.Turn) -> dict[str, Any]:
    return next(e for e in turn.events if e["kind"] == "proposal")


def asks_settings(fake: FakeProvider) -> bool:
    """Whether the chat model was asked for the rest of the message with the settings in it."""
    return any(
        "also asked for the export settings" in str(r["messages"][-1]["content"])
        for r in fake.requests
    )


# -- question S: the values of the settings named on a themed pick ----------------------------
VERTICAL_NO_SUBS = "a short piece on their work, upright, and drop the subtitles"


def test_a_themed_pick_sets_the_settings_its_message_names_with_their_values(
    tmp_path: Path,
) -> None:
    script = Script(
        {**THEMED, "settings": ["captions", "vertical"]},
        values={"values": {"captions": "off", "vertical": "on"}},
    )
    fake, turn = themed(tmp_path, VERTICAL_NO_SUBS, script)
    assert script.asked == ["main", "values"]
    assert proposal(turn)["output"] == {"captions": False, "vertical": True}
    assert not asks_settings(fake)  # the model is not asked for them


@pytest.mark.parametrize("name", ["vertical", "captions", "loudnorm", "smart_tail", "speech_aware"])
def test_an_off_is_an_explicit_false_for_every_boolean_setting(name: str, tmp_path: Path) -> None:
    """The Export panel turns loudness normalisation on by default: an off is sent as false."""
    script = Script({**THEMED, "settings": [name]}, values={"values": {name: "off"}})
    _fake, turn = themed(tmp_path, f"a video about their work, {name} off", script)
    assert proposal(turn)["output"] == {name: False}


@pytest.mark.parametrize("word", ["fade", "cut"])
def test_a_transition_takes_fade_or_cut(word: str, tmp_path: Path) -> None:
    script = Script({**THEMED, "settings": ["transition"]}, values={"values": {"transition": word}})
    _fake, turn = themed(tmp_path, "a piece about their work with plain joins", script)
    assert proposal(turn)["output"] == {"transition": word}


def _today(tmp: Path, text: str, script: Script, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The turn with the settings question switched off: what main does."""
    with monkeypatch.context() as m:
        m.setattr(ToolCalls, "_output_values", lambda self, picked: {})
        fake, turn = themed(tmp, text, script)
    return _hash(fake.requests, tmp, turn), _hash(turn.view()["events"], tmp, turn)


INVALID = [
    {"values": {"captions": "off"}},  # a setting named left out
    {"values": {"captions": "off", "vertical": "on", "loudnorm": "on"}},  # one more
    {"values": {"captions": "no", "vertical": "on"}},  # no answer of its own
    {"values": {"captions": False, "vertical": "on"}},  # not a word
    {"values": {"captions": "off", "transition": "cut"}},  # a setting not named
    {"values": {}},
    {},
    {"values": {"captions": "off", "vertical": "on"}, "why": "x"},
    {"values": ["off", "on"]},
    [],
    "null",
    "not json at all",
    "",
    {"values": {"captions": "fade", "vertical": "cut"}},
    {"values": {"captions": "on|off", "vertical": "on|off"}},  # the JSON-only shape copied
]


@pytest.mark.parametrize("answer", INVALID)
def test_an_invalid_answer_leaves_the_turn_as_on_main(
    answer: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fields = {**THEMED, "settings": ["captions", "vertical"]}
    want = _today(tmp_path / "a", VERTICAL_NO_SUBS, Script(fields), monkeypatch)
    script = Script(fields, values=answer)
    b = tmp_path / "b"
    fake, turn = themed(b, VERTICAL_NO_SUBS, script)
    assert script.asked == ["values"]  # the reading is the one of the first turn, kept
    assert (_hash(fake.requests, b, turn), _hash(turn.view()["events"], b, turn)) == want
    assert asks_settings(fake)


@pytest.mark.parametrize(
    "answer", [RuntimeError("down"), lambda: (time.sleep(1.0), Reply("{}", [], {}))[1]]
)
def test_a_failed_or_late_answer_leaves_the_model_to_set_them(answer: Any, tmp_path: Path) -> None:
    script = Script({**THEMED, "settings": ["captions"]}, values=answer)
    fake = FakeProvider([*TEXT, *PICK, MODELS, *DONE])
    turn = played(fake, project(tmp_path, segments=SEQ), "x", reader(script, deadline=0.3))
    assert script.asked == ["main", "values"] and asks_settings(fake)
    assert turn.status == "done"


@pytest.mark.parametrize(
    "fields",
    [
        {**THEMED},  # no setting named (a platform)
        {**THEMED, "output": False, "settings": ["captions"]},
        {"edit": True, "output": True, "settings": ["captions"]},  # not a themed pick
    ],
    ids=["none-named", "no-output", "not-themed"],
)
def test_the_question_is_not_asked_on_other_turns(fields: dict[str, Any], tmp_path: Path) -> None:
    script = Script(fields, values={"values": {"captions": "on"}})
    themed(tmp_path, "a video about their work", script)
    assert "values" not in script.asked


def test_a_failed_reading_asks_nothing_more(tmp_path: Path) -> None:
    script = Script({**THEMED, "settings": ["captions"]}, values={"values": {"captions": "on"}})
    script.main["v"] = 1  # no valid reading
    themed(tmp_path, "a video about their work, captions on", script)
    assert script.asked == ["main"]


def test_another_ask_goes_to_the_model_alone(tmp_path: Path) -> None:
    script = Script(
        {**THEMED, "color": True, "settings": ["captions"]}, values={"values": {"captions": "on"}}
    )
    chat = [edit({"op": "color", "mode": "auto"}, {"op": "set_output", "captions": False})]
    fake, turn = themed(tmp_path, "their work, brighter colours, with subtitles", script, chat)
    event = proposal(turn)
    assert event["output"] == {"captions": True}  # the read value, not the model's
    assert event["color"]
    rest = fake.requests[-1]["messages"][-1]["content"]
    assert "the colors" in rest and "export settings" not in rest


def test_a_setting_the_model_was_not_asked_for_and_nobody_named_is_left_out(
    tmp_path: Path,
) -> None:
    """The model asked for the colors alone also sends a vertical the message never names: the
    filter of the model's ops keeps vertical, the reader's settings op does not take it."""
    script = Script(
        {**THEMED, "color": True, "settings": ["captions"]}, values={"values": {"captions": "on"}}
    )
    model = {"op": "set_output", "captions": False, "vertical": True}
    chat = [edit({"op": "color", "mode": "auto"}, model)]
    fake, turn = themed(tmp_path, "their work, brighter colours, with subtitles", script, chat)
    assert "export settings" not in fake.requests[-1]["messages"][-1]["content"]
    assert proposal(turn)["output"] == {"captions": True}


def test_settings_the_picks_cannot_take_are_left_to_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = {"op": "set_output", "captions": False}
    real = ToolCalls._with_picks

    def refused(self: Any, picked: Any, ops: Any = ()) -> Any:
        return (None, "refused") if code in list(ops) else real(self, picked, ops)

    monkeypatch.setattr(ToolCalls, "_with_picks", refused)
    script = Script({**THEMED, "settings": ["captions"]}, values={"values": {"captions": "off"}})
    fake, turn = themed(tmp_path, "their work, no subtitles", script)
    assert asks_settings(fake)
    assert proposal(turn)["output"]["captions"] is True  # the model's, as on main


def test_added_clips_get_the_read_settings_too(tmp_path: Path) -> None:
    script = Script(
        {**THEMED, "clips": "add", "settings": ["vertical"]}, values={"values": {"vertical": "on"}}
    )
    fake, turn = themed(tmp_path, "add a bit more of their work, upright", script)
    assert script.asked == ["main", "one", "values"]
    event = proposal(turn)
    assert event["output"] == {"vertical": True} and not asks_settings(fake)
    assert [e["name"] for e in turn.events if e["kind"] == "tool"] == [best_talk.NAME]


def setting_lines(read: IntentReader) -> list[list[str]]:
    """The settings listed in each settings question the reader asked."""
    assert isinstance(read.provider, FakeProvider)
    return [
        [line[2:].split(":")[0] for line in system.splitlines() if line.startswith("- ")]
        for r in read.provider.requests
        if (system := r["messages"][0]["content"]).startswith(intent_reader.VALUES_PROMPT)
    ]


ONLY_REGEX = [  # the reader names vertical only; the regexes' loose words find one more
    ("make a vertical video of where they talk about their work", "speech_aware"),
    ("make a vertical video about the end of the trip", "smart_tail"),
]


@pytest.mark.parametrize("sends", [False, True], ids=["model-sends-vertical", "model-sends-both"])
@pytest.mark.parametrize(("text", "extra"), ONLY_REGEX)
def test_only_the_settings_the_reader_names_are_asked_and_set_by_code(
    text: str, extra: str, sends: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A setting only the regexes found is not asked about and not set by code: the model's own
    value of it is kept as on main, in one op with the value code read for vertical."""
    fields = {**THEMED, "settings": ["vertical"]}
    model = {"op": "set_output", "vertical": False, **({extra: True} if sends else {})}
    chat = [edit(model), *DONE]
    with monkeypatch.context() as m:
        m.setattr(ToolCalls, "_output_values", lambda self, picked: {})
        _fake, today = themed(tmp_path / "a", text, Script(fields), chat)
    script = Script(fields, values={"values": {"vertical": "on"}})
    read = reader(script)
    fake = FakeProvider([*TEXT, *PICK, *chat])
    turn = played(fake, project(tmp_path / "b", segments=SEQ), text, read)
    assert setting_lines(read) == [["vertical"]]
    assert extra in (intent.Intent.from_regex(text).settings or ())  # what the test is about
    want = {**proposal(today)["output"], "vertical": True}
    assert proposal(turn)["output"] == want
    assert (extra in want) is sends  # kept by today's filter only when the model sends it
    assert asks_settings(fake)  # asked as on main, for the setting the reader did not name


def test_the_same_message_is_asked_once(tmp_path: Path) -> None:
    fields = {**THEMED, "settings": ["captions"]}
    first = Script(fields, values={"values": {"captions": "off"}})
    themed(tmp_path / "a", "their work without subtitles", first)
    again = Script(fields, values={"values": {"captions": "on"}})
    _fake, turn = themed(tmp_path / "b", "their work without subtitles", again)
    assert again.asked == []  # both readings kept
    assert proposal(turn)["output"] == {"captions": False}


# -- question M: whether a dialogue-only request asks for more ---------------------------------
CASES = {c["id"]: c["message"] for c in dialogue.ce.load_cases()}
PLAIN = [("mx-keep-dialogue-only", dialogue.KEEP), ("cl-start-over-dialogue", dialogue.START_OVER)]
MIXED = [
    ("dm-dialogue-then-reorder", dialogue.KEEP),
    ("dm-dialogue-plus-one", dialogue.KEEP),
    ("dm-dialogue-part", dialogue.KEEP),
]


def talk_turn(text: str, read: Any) -> tuple[FakeProvider, session.Turn]:
    fake = FakeProvider([Reply("Here is what I would do.", [], {}) for _ in range(6)])
    proj = session.Project(list(dialogue.CANDS), list(dialogue.SEQ), durations(), "", "key0")
    return fake, played(fake, proj, text, read)


def _model_s(text: str, fields: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Any:
    with monkeypatch.context() as m:
        m.setattr(dialogue_only, "offer", lambda turn, reader: False)
        fake, turn = talk_turn(text, reader(Script(fields)))
    return fake.requests, [e["kind"] for e in turn.view()["events"]]


@pytest.mark.parametrize(("cid", "fields"), PLAIN)
def test_a_plain_request_is_built_by_code(cid: str, fields: dict[str, Any]) -> None:
    script = Script(fields, more={"more": False})
    fake, turn = talk_turn(CASES[cid], reader(script))
    assert script.asked == ["main", "more"] and fake.requests == []
    assert proposal(turn)["summary"].endswith(dialogue_only.ONLY_REMOVALS)


@pytest.mark.parametrize(
    "answer",
    [{"more": True}, {"more": "false"}, {"more": 0}, {}, {"more": False, "x": 1}, "", "[]"],
)
@pytest.mark.parametrize(("cid", "fields"), [*PLAIN, *MIXED])
def test_more_or_no_valid_answer_is_the_model_s_turn_as_before(
    cid: str, fields: dict[str, Any], answer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    want = _model_s(CASES[cid], fields, monkeypatch)
    script = Script(fields, more=answer)
    fake, turn = talk_turn(CASES[cid], reader(script))
    assert script.asked == ["more"]  # the reading is the one of the first turn, kept
    assert (fake.requests, [e["kind"] for e in turn.view()["events"]]) == want


@pytest.mark.parametrize(
    "answer", [RuntimeError("down"), lambda: (time.sleep(1.0), Reply('{"more":false}', [], {}))[1]]
)
def test_a_failed_or_late_answer_is_the_model_s_turn(answer: Any) -> None:
    script = Script(dialogue.KEEP, more=answer)
    fake, turn = talk_turn("x", reader(script, deadline=0.3))
    assert script.asked == ["main", "more"] and fake.requests and turn.status == "done"


@pytest.mark.parametrize(
    ("fields", "seq"),
    [
        ({"edit": True, "remove": True}, None),  # no dialogue asked
        ({**dialogue.KEEP, "subject_is": "topic"}, None),  # picks among the dialogue
        (dialogue.KEEP, [dialogue.row("d1")]),  # nothing to remove
    ],
    ids=["other", "topic", "nothing-to-remove"],
)
def test_more_is_asked_only_where_code_would_build(fields: dict[str, Any], seq: Any) -> None:
    fake = FakeProvider([Reply("Here is what I would do.", [], {}) for _ in range(6)])
    cands, rows = list(dialogue.CANDS), list(dialogue.SEQ if seq is None else seq)
    script = Script(fields, more={"more": False})
    played(fake, session.Project(cands, rows, durations(), "", "key0"), "x", reader(script))
    assert "more" not in script.asked


def test_more_is_asked_once_per_message() -> None:
    talk_turn("only the talking, please", reader(Script(dialogue.KEEP, more={"more": False})))
    again = Script(dialogue.KEEP, more={"more": True})
    fake, _turn = talk_turn("only the talking, please", reader(again))
    assert again.asked == [] and fake.requests == []


# -- the questions themselves ----------------------------------------------------------------
def test_a_provider_without_schemas_is_asked_for_json_in_words() -> None:
    script = Script({}, values={"values": {"captions": "on"}}, more={"more": True})
    fake = FakeProvider([script] * 4, caps=Capabilities(True, False))
    read = IntentReader(fake)
    assert read.settings_values("t", ["captions"]) == {"captions": True}
    assert read.asks_more("t") is True
    for r in fake.requests:
        assert r["schema"] is None and "Reply with JSON only" in r["messages"][0]["content"]
        assert r["deterministic"] and r["messages"][1] == {"role": "user", "content": "t"}
    values, more = (r["messages"][0]["content"] for r in fake.requests)
    # each shape shown is a safe one to copy: no valid value, or the model's turn
    assert values.endswith('{"values":{"captions":"on|off"}}')
    assert more.endswith('in this shape: {"more":true}')
    assert intent_reader.parse_values({"values": {"captions": "on|off"}}, ["captions"]) is None


def test_the_schemas_hold_the_named_settings_only() -> None:
    script = Script({}, values={"values": {"captions": "on", "transition": "cut"}})
    fake = FakeProvider([script])
    got = IntentReader(fake).settings_values("t", ["transition", "captions"])
    assert got == {"captions": True, "transition": "cut"}
    inner = fake.requests[0]["schema"]["properties"]["values"]
    assert inner["required"] == ["captions", "transition"]
    assert inner["properties"]["transition"]["enum"] == ["fade", "cut"]
    assert "- captions:" in fake.requests[0]["messages"][0]["content"]
    assert "- vertical:" not in fake.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize("named", [[], ["colour"]])
def test_no_question_without_a_known_setting(named: list[str]) -> None:
    fake = FakeProvider([])
    assert IntentReader(fake).settings_values("t", named) is None and fake.requests == []


@pytest.mark.parametrize("reply", [*INVALID, None, 3, {"values": None}])
def test_parse_values_takes_no_invalid_answer_and_raises_nothing(reply: Any) -> None:
    got = reply if not isinstance(reply, str) else None
    assert intent_reader.parse_values(got, ("captions", "vertical")) is None


@pytest.mark.parametrize(
    "reply", [None, [], {}, {"more": 1}, {"more": None}, {"more": True, "a": 1}]
)
def test_parse_more_takes_no_invalid_answer(reply: Any) -> None:
    assert intent_reader.parse_more(reply) is None
