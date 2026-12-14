"""AI Chat's model reading of a user message (#1167, :mod:`cutpoint.assistant.intent_reader`):
the reply's validation, its merge with the regexes' reading, the request on the JSON-schema and
the JSON-only path, the fallbacks (deadline, invalid reply, error, cancel), the cache,
``assistant.read_intent`` and a non-English length that reaches the model's goal line.

The model is the scripted ``FakeProvider``; every message is invented.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from assistant_helpers import (
    KEY,
    FakeProvider,
    Reply,
    Wire,
    _chunks,
    _Resp,
    an_reply,
    call,
    oa_reply,
    project,
    rs_reply,
    rs_text,
)
from conftest import set_config
from cutpoint.assistant import intent, intent_reader, providers, session
from cutpoint.assistant.intent import AT_LEAST, AT_MOST, Intent
from cutpoint.assistant.intent_reader import (
    HOSTED_DEADLINE_S,
    INTENT_VERSION,
    JSON_ONLY,
    LOCAL_DEADLINE_S,
    PROMPT,
    SCHEMA,
    IntentReader,
    parse,
)
from cutpoint.assistant.providers import (
    AnthropicProvider,
    Capabilities,
    OllamaProvider,
    OpenAIProvider,
    ProviderError,
)
from test_assistant_routes import ask, use
from test_assistant_routes import proj as proj

FLAGS = intent_reader.FLAGS


def answer(**fields: Any) -> dict[str, Any]:
    """A valid reply: nothing asked, with ``fields`` changed."""
    return {
        "v": INTENT_VERSION,
        "target_seconds": None,
        "length_bound": "about",
        "length_change_seconds": None,
        **dict.fromkeys(FLAGS, False),
        **fields,
    }


def reply(**fields: Any) -> Reply:
    return Reply(json.dumps(answer(**fields)))


# -- the reply: valid only whole --------------------------------------------------------------

PARSED = [
    (answer(), Intent()),
    (answer(target_seconds=90), Intent(target_seconds=90.0)),
    (answer(target_seconds=90.5, edit=True, mix=True), Intent(90.5, edit=True, mix=True)),
    (answer(target_seconds=0.4), Intent(target_seconds=1.0)),  # clamped to 1 s
    (answer(target_seconds=10**6), Intent(target_seconds=36000.0)),  # clamped to 10 h
    (answer(remove=True, clear=True), Intent(remove=True, clear=True)),
    (answer(advice=True, dialogue=True), Intent(advice=True, dialogue=True)),
    (answer(edit=True, color=True), Intent(edit=True, color=True)),  # #1478
    # a length's bound (#1478); about without a length
    (answer(target_seconds=60, length_bound="at_most"), Intent(60.0, length_bound=AT_MOST)),
    (answer(target_seconds=60, length_bound="at_least"), Intent(60.0, length_bound=AT_LEAST)),
    (answer(length_bound="at_most"), Intent()),
    # a signed change to the whole video's length (#1787); 0 is none, clamped to 10 h
    (answer(length_change_seconds=30, edit=True), Intent(edit=True, length_change=30.0)),
    (answer(length_change_seconds=-60.5), Intent(length_change=-60.5)),
    (answer(length_change_seconds=0), Intent()),
    (answer(length_change_seconds=-(10**6)), Intent(length_change=-36000.0)),
]
INVALID = [
    None,
    [],
    "{}",
    {k: v for k, v in answer().items() if k != "mix"},  # a field missing
    {k: v for k, v in answer().items() if k != "v"},
    {**answer(), "ids": ["m3"]},  # a field of another schema
    answer(v=INTENT_VERSION - 1),  # an older version
    answer(v=INTENT_VERSION + 1),
    answer(v=True),
    answer(v="2"),
    answer(edit=1),  # flags are true or false
    answer(edit="true"),
    answer(dialogue=None),
    answer(color=None),
    answer(length_bound="under"),  # not one of the bounds
    answer(length_bound=None),
    {k: v for k, v in answer().items() if k != "length_bound"},
    answer(target_seconds="90"),
    answer(target_seconds=True),
    answer(target_seconds=0),  # no length: null
    answer(target_seconds=-30),
    answer(target_seconds=float("nan")),
    answer(target_seconds=float("inf")),
    answer(length_change_seconds="30"),
    answer(length_change_seconds=True),
    answer(length_change_seconds=float("nan")),
    {k: v for k, v in answer().items() if k != "length_change_seconds"},
]


@pytest.mark.parametrize(("raw", "want"), PARSED)
def test_a_whole_valid_reply_is_an_intent(raw: dict[str, Any], want: Intent) -> None:
    assert parse(raw) == want


@pytest.mark.parametrize("raw", INVALID)
def test_anything_else_is_no_reading(raw: Any) -> None:
    assert parse(raw) is None


def test_the_schema_requires_every_field_and_no_other() -> None:
    want = {"v", "target_seconds", "length_bound", "length_change_seconds", *FLAGS}
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"]) == want
    assert SCHEMA["properties"]["length_bound"]["enum"] == ["about", "at_most", "at_least"]
    assert SCHEMA["additionalProperties"] is False


# -- the merge: the model's length, a flag either sets, the regexes without a reading ---------

MERGED = [
    # no reading: the regexes' as it is, their bound too
    (Intent(target_seconds=60, edit=True), None, Intent(target_seconds=60, edit=True)),
    (Intent(60, length_bound=AT_MOST), None, Intent(60, length_bound=AT_MOST)),
    # the model's length and bound decide (#1478)
    (Intent(target_seconds=60), Intent(target_seconds=90), Intent(target_seconds=90)),
    (Intent(60, length_bound=AT_MOST), Intent(60), Intent(60)),
    (Intent(60), Intent(60, length_bound=AT_LEAST), Intent(60, length_bound=AT_LEAST)),
    (Intent(60, length_bound=AT_MOST), Intent(edit=True), Intent(edit=True)),
    # the model fills a length the regexes did not find
    (Intent(), Intent(target_seconds=90, edit=True), Intent(target_seconds=90, edit=True)),
    # a model's false never undoes a regex that fired; a mix is the model's alone (#1478)
    (Intent(mix=True, dialogue=True), Intent(), Intent(dialogue=True)),
    (Intent(color=True), Intent(), Intent(color=True)),
    (Intent(), Intent(color=True), Intent(color=True)),
    # the model may unlock removal and clearing
    (
        Intent(edit=True),
        Intent(remove=True, clear=True),
        Intent(edit=True, remove=True, clear=True),
    ),
    (Intent(), Intent(mix=True, dialogue=True), Intent(mix=True, dialogue=True)),
    (Intent(), Intent(advice=True), Intent(advice=True)),
    # a length an English rule set aside: no length from the model, nor its bound
    (Intent(length_excluded=True), Intent(target_seconds=300), Intent(length_excluded=True)),
    (
        Intent(length_excluded=True),
        Intent(300, length_bound=AT_MOST),
        Intent(length_excluded=True),
    ),
    # a change to the length (#1787): the regexes' wins and takes the model's length's place
    (
        Intent(length_excluded=True, length_change=30),
        Intent(target_seconds=279.5),
        Intent(length_excluded=True, length_change=30),
    ),
    (
        Intent(length_change=30),
        Intent(length_change=60),
        Intent(length_change=30),
    ),
    # the model's change where the regexes read none, as its length decides, also where they
    # set a length aside; not a clip's or each clip's change (change_excluded); its own length
    # wins
    (Intent(), Intent(length_change=-60), Intent(length_change=-60)),
    (Intent(), Intent(target_seconds=279.5, length_change=30), Intent(target_seconds=279.5)),
    (Intent(target_seconds=120), Intent(length_change=30), Intent(length_change=30)),
    (
        Intent(length_excluded=True),
        Intent(length_change=5),
        Intent(length_excluded=True, length_change=5),
    ),
    (
        Intent(length_excluded=True, change_excluded=True),
        Intent(length_change=5),
        Intent(length_excluded=True, change_excluded=True),
    ),
    # a target that is only the change's size ("30 Sekunden länger": 30 and 30): the change
    (Intent(), Intent(target_seconds=30, length_change=30), Intent(length_change=30)),
    (Intent(), Intent(target_seconds=60, length_change=-60), Intent(length_change=-60)),
    # trims_time is the regexes' alone: kept as they read it
    (Intent(trims_time=True), Intent(remove=True), Intent(remove=True, trims_time=True)),
    # advice read only from the question mark: an edit without advice from the model ends it
    (Intent(advice=True, advice_default=True), Intent(edit=True), Intent(edit=True)),
    (
        Intent(advice=True, advice_default=True),
        Intent(edit=True, advice=True),
        Intent(edit=True, advice=True, advice_default=True),
    ),
    (
        Intent(advice=True, advice_default=True),
        Intent(),
        Intent(advice=True, advice_default=True),
    ),
    # advice read from an advice word stays
    (Intent(advice=True, edit=True), Intent(edit=True), Intent(advice=True, edit=True)),
]


@pytest.mark.parametrize(("regex", "model", "want"), MERGED)
def test_the_merge_takes_the_models_length_and_either_readings_flags(
    regex: Intent, model: Intent | None, want: Intent
) -> None:
    assert intent.merge(regex, model) == want


def test_advice_from_the_model_still_cancels_an_edit_question() -> None:
    text = "¿qué opinas del cut final?"  # invented: "cut" reads as an edit to the regexes
    regex = Intent.from_regex(text)
    assert session.Turn._asks_edit(SimpleNamespace(text=text, intent=regex)) is True
    merged = intent.merge(regex, Intent(advice=True))
    assert session.Turn._asks_edit(SimpleNamespace(text=text, intent=merged)) is False


@pytest.mark.parametrize(
    "text",
    [
        "trim the first 5 minutes",
        "make it 30 s longer",
        "make each clip 5 s",
        "remove the clip at 3 minutes",
        "cut 2 minutes from the intro",
    ],
)
def test_a_place_a_change_or_a_clip_length_takes_no_length_from_the_model(text: str) -> None:
    regex = Intent.from_regex(text)
    assert regex.target_seconds is None and regex.length_excluded
    assert intent.merge(regex, Intent(target_seconds=300, edit=True)).target_seconds is None


@pytest.mark.parametrize(
    ("text", "guess", "target", "removes"),
    [
        # a length in another language: the model's, and so is its removal (invented)
        ("fais une vidéo de 3 minutes", 180, 180, True),
        ("gör en video på 3 min", 180, 180, True),
        ("video de 1:30", 90, 90, True),
        ("sobre 45s", 45, 45, True),
        # a removal at a time in another language: the model unlocks it
        ("lösche den Clip bei 1:30", None, None, True),
        # English rules that set a length aside keep it so, and block the model's removal
        ("trim the first 5 minutes", 300, None, False),
        ("cut 2 minutes from the intro", 120, None, False),
        ("make it 30 s longer", 30, None, False),
        ("make each clip 5 s", 5, None, False),
        ("m3 at 1:30 please", 90, None, False),
        # "per" without a clip noun is no clip's length (Italian "per favore")
        ("per favore, rendilo di 2 min", 120, 120, True),
        # a length left over beside the set-aside ones is the model's; removal stays blocked
        ("make each clip about 5 s and the whole video 2 minutes", 120, 120, False),
        ("make the whole video 2 minutes, each clip 5 s", 120, 120, False),
        ("trim the first 5 minutes so it's 3 min", 180, 180, False),
        # a place stays no length; a length the regexes read is the model's to settle (#1478)
        ("remove the clip at 3:00", 180, None, True),
        ("start over and build a 45 second reel", 300, 300, True),
    ],
)
def test_only_an_english_rule_that_fired_holds_the_model_back(
    text: str, guess: float | None, target: float | None, removes: bool
) -> None:
    model = Intent(target_seconds=guess, edit=True, remove=True)
    merged = intent.merge(Intent.from_regex(text), model)
    assert merged.target_seconds == target
    assert merged.remove is removes


@pytest.mark.parametrize(
    ("text", "removes"),
    [
        # time taken off in English: the model's removal does not count
        ("trim the first 5 minutes", False),
        ("cut 2 minutes from the intro", False),
        # a removal in another language: it does (invented)
        ("lösche den Clip mit dem Sturz", True),
        ("quita el clip del salto", True),
        # an English removal: the regexes' own
        ("remove the clip at 3:00", True),
        # words that only start like a trim verb are no trim
        ("ditch the cutscenes", True),
        ("drop the cute ones", True),
    ],
)
def test_the_model_unlocks_removal_only_without_an_english_trim(text: str, removes: bool) -> None:
    merged = intent.merge(Intent.from_regex(text), Intent(edit=True, remove=True, clear=True))
    assert merged.remove is removes
    assert merged.clear is (removes and not Intent.from_regex(text).trim_excluded)


@pytest.mark.parametrize(
    ("text", "model", "asks"),
    [
        # a polite request as a question in another language: the model's edit decides
        ("Kannst du daraus ein 90-Sekunden-Video machen?", Intent(90, edit=True), True),
        # English questions read as before, whatever the model says
        ("what would you trim?", Intent(edit=True), False),
        ("could we add the laugh?", Intent(edit=True), True),
    ],
)
def test_a_question_asks_an_edit_as_the_merge_reads_it(
    text: str, model: Intent, asks: bool
) -> None:
    merged = intent.merge(Intent.from_regex(text), model)
    assert session.Turn._asks_edit(SimpleNamespace(text=text, intent=merged)) is asks


# -- the request ------------------------------------------------------------------------------


def test_a_schema_provider_gets_the_schema_and_only_the_message() -> None:
    fake = FakeProvider([reply(target_seconds=90, edit=True)])
    got = IntentReader(fake).read("mach daraus ein 90-Sekunden-Video")
    assert got == Intent(target_seconds=90.0, edit=True)
    (sent,) = fake.requests
    assert sent["schema"] == SCHEMA and sent["tools"] is None
    assert sent["messages"] == [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": "mach daraus ein 90-Sekunden-Video"},
    ]


def test_a_provider_without_a_schema_is_asked_for_json_only() -> None:
    fake = FakeProvider(
        [Reply("Sure:\n```json\n" + json.dumps(answer(mix=True)) + "\n```")],
        caps=Capabilities(True, False),
    )
    assert IntentReader(fake).read("alterna las tomas con algo de charla") == Intent(mix=True)
    (sent,) = fake.requests
    assert sent["schema"] is None
    assert sent["messages"][0]["content"] == PROMPT + JSON_ONLY


def test_a_thinking_models_reasoning_field_is_read_when_its_text_is_empty() -> None:
    fake = FakeProvider([Reply("", reasoning=json.dumps(answer(edit=True)))])
    assert IntentReader(fake).read("rends-le plus court") == Intent(edit=True)


@pytest.mark.parametrize(
    "step",
    [
        Reply("I think they want a shorter video."),  # no JSON
        reply(v=INTENT_VERSION - 1),  # another version
        Reply(json.dumps({"target_seconds": 90})),  # not the whole schema
    ],
)
def test_an_invalid_reply_leaves_the_regexes(step: Reply) -> None:
    assert IntentReader(FakeProvider([step])).read("kürzer bitte") is None


def test_an_error_leaves_the_regexes() -> None:
    def fail(_messages: Any) -> Reply:
        raise ProviderError("Ollama answered 500: boom")

    assert IntentReader(FakeProvider([fail])).read("kürzer bitte") is None


def test_the_deadline_and_a_cancel_leave_the_regexes_without_waiting() -> None:
    gate = threading.Event()

    def slow(_messages: Any) -> Reply:
        gate.wait(5)
        return reply(edit=True)

    try:
        t0 = time.monotonic()
        assert IntentReader(FakeProvider([slow]), deadline=0.2).read("kürzer bitte") is None
        assert time.monotonic() - t0 < 2
        t0 = time.monotonic()
        reader = IntentReader(FakeProvider([slow]), deadline=30)
        assert reader.read("kürzer bitte", cancelled=lambda: True) is None
        assert time.monotonic() - t0 < 2
    finally:
        gate.set()


@pytest.mark.parametrize(
    ("make", "deadline"),
    [
        (lambda: OllamaProvider("http://127.0.0.1:11434", "m", 8192), LOCAL_DEADLINE_S),
        (lambda: OllamaProvider("http://localhost", "m", 8192), LOCAL_DEADLINE_S),
        (lambda: OllamaProvider("http://192.168.1.20:11434", "m", 8192), HOSTED_DEADLINE_S),
        (lambda: OpenAIProvider("http://localhost:1234", "m", 8192, None), HOSTED_DEADLINE_S),
        (lambda: AnthropicProvider("", "m", 0, "k"), HOSTED_DEADLINE_S),
        (lambda: FakeProvider([]), HOSTED_DEADLINE_S),  # local, but no Ollama
    ],
)
def test_only_an_ollama_on_this_machine_gets_the_longer_deadline(
    make: Any, deadline: float
) -> None:
    assert IntentReader(make()).deadline == deadline


def test_a_reading_is_cached_per_model_and_text() -> None:
    fake = FakeProvider([reply(edit=True), reply(mix=True), reply(advice=True)])
    reader = IntentReader(fake)
    assert reader.read("rends-le plus court") == Intent(edit=True)
    assert reader.read("rends-le plus court") == Intent(edit=True)  # from the cache
    assert len(fake.requests) == 1
    assert reader.read("mélange un peu") == Intent(mix=True)  # another text
    other = FakeProvider([reply(advice=True)])
    other.model = "other-model"  # type: ignore[misc]
    assert IntentReader(other).read("rends-le plus court") == Intent(advice=True)
    assert len(fake.requests) == 2 and len(other.requests) == 1


def test_an_invalid_reading_is_not_cached() -> None:
    fake = FakeProvider([Reply("no"), reply(edit=True)])
    reader = IntentReader(fake)
    assert reader.read("kürzer bitte") is None
    assert reader.read("kürzer bitte") == Intent(edit=True)


# -- in a turn --------------------------------------------------------------------------------


def run_turn(fake: FakeProvider, text: str, reader: IntentReader | None) -> session.Turn:
    turn = session.Turn(fake, project(), text, reader=reader)
    turn.start()
    assert turn.done.wait(10)
    return turn


def test_a_german_length_reaches_the_goal_line() -> None:
    text = "mach daraus ein 90-Sekunden-Video"  # invented
    assert Intent.from_regex(text).target_seconds is None  # the regexes read no length
    fake = FakeProvider([reply(target_seconds=90, edit=True), Reply("Gut."), Reply("Gut.")])
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.status == "done"
    assert turn.intent.target_seconds == 90.0
    chat = fake.requests[1]["messages"]
    assert any("The user asked for about 90 s." in str(m["content"]) for m in chat)


def test_a_german_question_asking_for_a_length_gets_the_auto_fill_offer() -> None:
    text = "Kannst du daraus ein 90-Sekunden-Video machen?"  # invented
    assert Intent.from_regex(text).advice  # the question mark alone reads advice
    fake = FakeProvider([reply(target_seconds=90, edit=True), Reply("Gut."), Reply("Gut.")])
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.status == "done" and not turn.intent.advice
    offers = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert offers and "didn't propose an edit" in offers[0]["summary"]


def test_a_german_start_over_answered_with_a_question_gets_the_codes_clear() -> None:
    text = "Fang bitte nochmal ganz von vorne an"  # invented
    assert not Intent.from_regex(text).clear  # the regexes read no clear
    p = project()
    p.target_total = 20.0
    fake = FakeProvider(
        [reply(remove=True, clear=True), Reply("Was möchtest du tun?"), Reply("Was?")]
    )
    turn = session.Turn(fake, p, text, reader=IntentReader(fake))
    turn.start()
    assert turn.done.wait(10)
    assert turn.status == "done" and turn.intent.clear
    events = turn.view()["events"]
    assert [e["kind"] for e in events] == ["proposal"]  # not the question above it
    assert events[0]["after"] == [] and "start over" in events[0]["summary"]
    [rebuild] = events[0]["suggestions"]
    assert rebuild["after"]  # the best moments that fit 20 s


def test_the_reader_asks_for_a_deterministic_reply_and_the_chat_does_not() -> None:
    fake = FakeProvider([reply(), Reply("Gut.")])
    run_turn(fake, "zeig mir die Momente", IntentReader(fake))
    assert [r["deterministic"] for r in fake.requests] == [True, False]


def test_without_a_reader_the_turn_asks_nothing_more() -> None:
    fake = FakeProvider([Reply("Gut.")])
    turn = run_turn(fake, "zeig mir die Momente", None)
    assert turn.status == "done" and len(fake.requests) == 1
    assert fake.requests[0]["schema"] is None  # the chat request, not an intent one


def test_a_failed_reading_never_fails_the_turn() -> None:
    def fail(_messages: Any) -> Reply:
        raise ProviderError("Ollama answered 500: boom")

    fake = FakeProvider([fail, Reply("Okay.")])
    turn = run_turn(fake, "show me the laughs", IntentReader(fake))
    assert turn.status == "done"
    assert turn.intent == Intent.from_regex("show me the laughs")


# -- assistant.read_intent --------------------------------------------------------------------


READER_FOR = intent_reader.reader_for  # read at import, before the suite turns it off


@pytest.fixture
def reader_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The route's real ``reader_for`` (conftest turns it off for every other test)."""
    monkeypatch.setattr(intent_reader, "reader_for", READER_FOR)


@pytest.mark.parametrize("on", [True, False])
def test_read_intent_turns_the_request_on_and_off(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, home: Path, proj, reader_on, on: bool
) -> None:
    if not on:
        set_config(home, assistant={"read_intent": False})
    fake = use(monkeypatch, FakeProvider([reply(), Reply("Gut.")] if on else [Reply("Gut.")]))
    _, seq, _ = proj
    assert ask(ui_client, "zeig mir die Momente", seq)["status"] == "done"
    schemas = [r["schema"] for r in fake.requests]
    assert schemas == ([SCHEMA, None] if on else [None])


def test_read_intent_must_be_true_or_false(home: Path) -> None:
    from cutpoint import config  # noqa: PLC0415

    set_config(home)
    assert config.assistant_settings().read_intent is True
    set_config(home, assistant={"read_intent": "no"})
    with pytest.raises(ValueError, match=r"assistant\.read_intent must be true or false"):
        config.get_config()


# -- deterministic sampling on each provider --------------------------------------------------

HI = [{"role": "user", "content": "hi"}]


def test_ollama_reads_at_temperature_0_without_a_presence_penalty(monkeypatch) -> None:
    wire = Wire(monkeypatch, _Resp(lines=_chunks("{}")), _Resp(lines=_chunks("{}")))
    p = OllamaProvider("http://127.0.0.1:11434", "qwen3.5:9b", 8192)
    p.chat(HI, deterministic=True)
    p.chat(HI)
    exact, chat = (s["json"]["options"] for s in wire.sent)
    assert exact == {k: v for k, v in chat.items() if k != "presence_penalty"} | {
        "temperature": 0.0
    }
    assert exact["num_ctx"] == chat["num_ctx"] == 8192  # the same context: no reload
    assert chat["temperature"] == 1.0 and chat["presence_penalty"] == 1.5  # the chat's own


def test_qwen_sampling_goes_only_to_a_qwen_model(monkeypatch) -> None:
    """#1478: another Ollama model keeps its own temperature, presence penalty and top_k."""
    wire = Wire(monkeypatch, _Resp(lines=_chunks("{}")))
    OllamaProvider("http://127.0.0.1:11434", "llama3.1", 8192).chat(HI)
    sent = wire.sent[0]["json"]["options"]
    assert sent["num_ctx"] == 8192
    assert not {"temperature", "presence_penalty", "top_k"} & set(sent)


def test_an_openai_compatible_server_that_refuses_temperature_is_asked_without_it(
    monkeypatch,
) -> None:
    refusal = _Resp({"error": {"message": "Unsupported parameter: 'temperature'"}}, 400)
    wire = Wire(monkeypatch, refusal, oa_reply("{}"), oa_reply("{}"), oa_reply("{}"))
    p = OpenAIProvider("http://localhost:1234", "m", 8192, None)
    p.chat(HI, deterministic=True)
    p.chat(HI, deterministic=True)  # remembered: not sent again
    p.chat(HI)
    sent = [s["json"] for s in wire.sent]
    assert sent[0]["temperature"] == 0
    assert all("temperature" not in body for body in sent[1:])


def test_openai_responses_and_anthropic_read_at_temperature_0(monkeypatch) -> None:
    wire = Wire(monkeypatch, rs_reply(rs_text("{}")), an_reply({"type": "text", "text": "{}"}))
    OpenAIProvider("", "gpt-6.1-sol", 0, KEY).chat(HI, deterministic=True)
    AnthropicProvider("", "m", 0, KEY).chat(HI, deterministic=True)
    assert [s["json"]["temperature"] for s in wire.sent] == [0, 0]


def test_anthropic_refusing_temperature_is_asked_once_without_it(monkeypatch) -> None:
    refusal = _Resp({"error": {"message": "temperature is not supported for this model"}}, 400)
    ok = an_reply({"type": "text", "text": "{}"})
    wire = Wire(monkeypatch, refusal, ok, an_reply({"type": "text", "text": "{}"}))
    p = AnthropicProvider("", "m", 0, KEY)
    assert p.chat(HI, deterministic=True).text == "{}"
    p.chat(HI, deterministic=True)
    sent = [s["json"] for s in wire.sent]
    assert sent[0]["temperature"] == 0 and "temperature" not in sent[1] | sent[2]


def test_a_subscription_sends_no_temperature(monkeypatch) -> None:
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(providers.cliproxy, "status", lambda p: {"logged_in": True, "error": None})

    def fake_chat(provider: str, payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(payload)
        return {"choices": [{"message": {"role": "assistant", "content": "{}"}}]}

    monkeypatch.setattr(providers.cliproxy, "chat", fake_chat)
    providers.SubscriptionProvider("codex", "", "gpt-5.6-sol", 0).chat(HI, deterministic=True)
    assert "temperature" not in sent[0]


@pytest.mark.parametrize(
    ("text", "model", "target", "bound"),
    [
        # bounds stay bounds: the regexes' without a reading, the model's with one (#1478)
        ("keep it under 2 minutes", None, 120, AT_MOST),
        ("at least 2 minutes please", None, 120, AT_LEAST),
        ("make it about 2 minutes", None, 120, "about"),
        ("höchstens zwei Minuten", Intent(120, edit=True, length_bound=AT_MOST), 120, AT_MOST),
        ("keep it under 2 minutes", Intent(120, edit=True, length_bound=AT_MOST), 120, AT_MOST),
        # "less than" and "shorter than" name no length
        ("make it less than 2 minutes", None, None, "about"),
        ("make it shorter than 2 minutes", None, None, "about"),
    ],
)
def test_a_length_keeps_its_bound_through_the_merge(
    text: str, model: Intent | None, target: float | None, bound: str
) -> None:
    merged = intent.merge(Intent.from_regex(text), model)
    assert (merged.target_seconds, merged.length_bound) == (target, bound)


# -- a change to the length in a turn (#1787) ---------------------------------------------------


@pytest.mark.parametrize(
    ("text", "change"),
    [
        # set aside as a change but read by the regexes too, or by the model alone
        ("make it longer by 30 s", 30),
        ("make it shorter by 30 s", -30),
        ("make it 30 seconds more", 30),
        ("make it 30 s longer", 30),
        # a clip's or each clip's change: no change from the model either
        ("make each clip 5 s longer", None),
        ("make m3 5 s longer", None),
        ("add 3 s before the crash", None),
        ("don't make it 30 s longer", None),  # negated
    ],
)
def test_the_models_change_is_taken_unless_a_clip_change_was_set_aside(
    text: str, change: float | None
) -> None:
    regex = Intent.from_regex(text)
    merged = intent.merge(regex, Intent(edit=True, length_change=change or 5))
    assert merged.length_change == change and merged.target_seconds is None


def test_a_change_the_regexes_set_aside_reaches_the_model() -> None:
    """The owner's D3: a change the English rules set aside is no longer lost when the model
    reads it (#1787)."""
    regex = Intent.from_regex("stretch it by 30 s")  # set aside ("by 30 s"), read by none
    assert regex.length_excluded and regex.length_change is None and not regex.change_excluded
    assert intent.merge(regex, Intent(edit=True, length_change=30)).length_change == 30


def test_30_s_longer_keeps_its_change_when_the_model_does_the_sum() -> None:
    regex = Intent.from_regex("make it 30 s longer")
    merged = intent.merge(regex, Intent(target_seconds=279.5, edit=True))
    assert merged.target_seconds is None and merged.length_change == 30


@pytest.mark.parametrize(
    ("text", "target"), [("make it 30 s longer", 54), ("make it 10 s shorter", 14)]
)
def test_an_english_change_is_fitted_to_the_planned_length_plus_it(
    text: str, target: float
) -> None:
    fake = FakeProvider([Reply("Ok."), Reply("Ok.")])
    turn = run_turn(fake, text, None)  # the sequence is 24 s (10 + 4 + 10)
    assert turn.intent.target_seconds == target and turn.intent.length_bound == "about"
    rules = fake.requests[0]["messages"][0]["content"]
    assert (
        f'The user asks for about {target} s: use {{"op": "fit_to", "seconds": {target}}}' in rules
    )


@pytest.mark.parametrize("text", ["make it 0.5 s longer", "make it 0.5 s shorter"])
def test_a_change_within_fit_tos_tolerance_gets_no_fit_rule(text: str) -> None:
    """A change fit_to would refuse as already there (0.5 s on 24 s, within its 0.5 s or 3 %)
    gets no fit_to rule; the target stays, for the window and the send-back (#1787)."""
    fake = FakeProvider([Reply("Ok."), Reply("Ok.")])
    turn = run_turn(fake, text, None)
    assert turn.intent.target_seconds in (24.5, 23.5)
    messages = fake.requests[0]["messages"]
    assert "The user asks for about" not in messages[0]["content"]
    # the goal line still gives the length, without sending the model to fit_to
    goal = next(m["content"] for m in messages if "The user asked for about" in m["content"])
    assert "a proposal must reach that length." in goal and "fit_to does it" not in goal


def test_a_small_changes_send_back_names_no_fit_to() -> None:
    """A proposal outside the window of a change too small for fit_to goes back with a note to
    add or lengthen clips, not to use fit_to (#1787)."""
    remove = call("propose_edit", summary="Removed the crash", ops=[{"op": "remove", "id": "m3"}])
    fake = FakeProvider([remove, Reply("Ok."), Reply("Ok.")])
    run_turn(fake, "make it 0.5 s longer", None)
    assert len(fake.requests) >= 2
    back = [
        str(m.get("content"))
        for m in fake.requests[1]["messages"]
        if "This proposal makes" in str(m.get("content"))
    ]
    assert back and "the user asked for about 24.5 s (+0.5 s)" in back[0]
    assert '"op": "fit_to"' not in back[0]


def test_a_change_fit_to_can_make_keeps_fit_to_in_the_goal_line() -> None:
    fake = FakeProvider([Reply("Ok."), Reply("Ok.")])
    run_turn(fake, "make it 30 s longer", None)
    goal = next(
        m["content"]
        for m in fake.requests[0]["messages"]
        if "The user asked for about" in m["content"]
    )
    assert "The user asked for about 54 s." in goal and "(fit_to does it)." in goal


def test_a_small_change_accepts_the_models_add() -> None:
    """A change under fit_to's tolerance: the model's own add that keeps to the window is the
    proposal, not sent back (#1787)."""
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Lengthened the jump",
                ops=[{"op": "trim", "id": "m2", "end": 51.0}],
            )
        ]
    )
    turn = run_turn(fake, "make it 0.5 s longer", None)
    assert turn.intent.target_seconds == 24.5
    assert "The user asks for about" not in fake.requests[0]["messages"][0]["content"]
    [prop] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert prop["length"] == 25.0 and len(fake.requests) == 1


def test_a_german_change_from_the_reader_reaches_the_fit_rule() -> None:
    text = "Mach das Video eine halbe Minute länger"  # invented
    assert Intent.from_regex(text).length_change is None  # the regexes read none
    fake = FakeProvider([reply(length_change_seconds=30, edit=True), Reply("Gut."), Reply("Gut.")])
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.intent.target_seconds == 54.0
    chat = fake.requests[1]["messages"]
    assert any("The user asked for about 54 s." in str(m["content"]) for m in chat)
