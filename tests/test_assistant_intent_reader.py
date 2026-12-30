"""AI Chat's model reading of a user message (#1167, :mod:`cutpoint.assistant.intent_reader`):
the reply's validation, its merge with the regexes' reading, the request on the JSON-schema and
the JSON-only path, the fallbacks (deadline, invalid reply, error, cancel), the cache,
``assistant.read_intent`` and a non-English length that reaches the model's goal line.

The model is the scripted ``FakeProvider``; every message is invented.
"""

from __future__ import annotations

import dataclasses
import json
import re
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
from cutpoint.assistant import intent, intent_reader, ops, providers, session
from cutpoint.assistant.intent import AT_LEAST, AT_MOST, BETWEEN, EXACTLY, Intent
from cutpoint.assistant.intent_reader import (
    HOSTED_DEADLINE_S,
    INTENT_VERSION,
    JSON_ONLY,
    LOCAL_DEADLINE_S,
    ONE_JSON_ONLY,
    ONE_PROMPT,
    ONE_SCHEMA,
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
    return {"v": INTENT_VERSION, **intent_reader.EMPTY, **fields}


def reply(**fields: Any) -> Reply:
    return Reply(json.dumps(answer(**fields)))


def named(**values: Any) -> dict[str, Any]:
    """A reply's ``settings``: ``values`` for the settings named, none for every other."""
    return {**intent_reader.EMPTY["settings"], **values}


def without(*names: str, **fields: Any) -> dict[str, Any]:
    """:func:`answer` with the fields ``names`` left out."""
    return {k: v for k, v in answer(**fields).items() if k not in names}


def nulls(raw: dict[str, Any], read: Intent | None = None) -> tuple[str, ...]:
    """The numbers ``raw`` gives as null, or that its reading ``read`` drops ("change_seconds":
    0, F4 of #1998): unread, so the regexes' stand (#1787), when ``read`` has no number or range
    at all; once it has one, none (#1749)."""
    if read is not None and any(
        n is not None
        for n in (
            read.target_seconds,
            read.length_change,
            read.cut_seconds,
            read.change_factor,
            read.clip_seconds,
            read.keep_range,
            read.cut_range,
        )
    ):
        return ()
    if read is None:
        return tuple(sorted(n for n in intent_reader.UNREAD_NULL if n in raw and raw[n] is None))
    return tuple(sorted(n for n in intent_reader.UNREAD_NULL if n in raw))


NULLS = nulls(answer())  # every number of a reply that gives none


# -- the reply: valid with every field it gives -------------------------------------------------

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
    (answer(target_seconds=60, length_bound="exactly"), Intent(60.0, length_bound=EXACTLY)),
    (answer(length_bound="at_most"), Intent()),
    # a window: both ends, code's bound; a longer end not over the target is none (#1787)
    (
        answer(target_seconds=120, max_seconds=180),
        Intent(120.0, max_seconds=180.0, length_bound=BETWEEN),
    ),
    (answer(target_seconds=120, max_seconds=120), Intent(120.0)),
    (answer(target_seconds=120, max_seconds=60), Intent(120.0)),
    (answer(max_seconds=180), Intent()),
    # a change to the whole video (#1787): added, a length to fit to; taken off, a cut;
    # 0 none; clamped to 10 h
    (answer(change_seconds=30, edit=True), Intent(edit=True, length_change=30.0)),
    (answer(change_seconds=0), Intent()),
    (answer(change_seconds=10**6), Intent(length_change=36000.0)),
    (answer(change_seconds=-60.5), Intent(cut_seconds=60.5, trims_time=True)),
    (answer(change_seconds=-(10**6)), Intent(cut_seconds=36000.0, trims_time=True)),
    (
        answer(change_seconds=-30, change_from="start"),
        Intent(cut_seconds=30.0, cut_from="start", trims_time=True, names_part=True),
    ),
    (
        answer(change_seconds=-30, change_from="end"),
        Intent(cut_seconds=30.0, cut_from="end", trims_time=True, names_part=True),
    ),
    (answer(change_seconds=30, change_from="end"), Intent(length_change=30.0)),
    (answer(change_from="start"), Intent()),
    # a share of the current length (#1787): over 0, up to 10, 1 none
    (answer(change_factor=0.5), Intent(change_factor=0.5)),
    (answer(change_factor=1), Intent()),
    (answer(change_factor=0), Intent()),
    (answer(change_factor=11), Intent()),
    # a clip's length
    (answer(clip_seconds=8), Intent(clip_seconds=8.0)),
    (answer(clip_seconds=0), Intent()),
    # a range of the edit, kept or cut (#1787); none without both times or out of order
    (
        answer(range_action="keep", range_from=120, range_to=180),
        Intent(keep_range=(120.0, 180.0), names_part=True),
    ),
    (
        answer(range_action="cut", range_from=60, range_to=90),
        Intent(cut_range=(60.0, 90.0), trims_time=True, names_part=True),
    ),
    (answer(range_action="keep", range_from=180, range_to=120), Intent()),
    (answer(range_action="cut", range_from=-5, range_to=10), Intent()),
    (answer(range_action="keep", range_from=120), Intent()),
    (answer(range_from=120, range_to=180), Intent()),
    # the pauses, the export and the names
    (answer(pauses="dead_air"), Intent(tightens=True)),
    (answer(pauses="every_pause"), Intent(every_pause=True)),
    # ... and which clips they come out of (#1462), none beside no pauses
    (answer(pauses="dead_air", pauses_clips="all"), Intent(tightens=True, pauses_clips="all")),
    (
        answer(pauses="every_pause", pauses_clips="named"),
        Intent(every_pause=True, pauses_clips="named"),
    ),
    (answer(pauses_clips="all"), Intent()),
    (answer(output=True, edit=True), Intent(output=True, edit=True)),
    (answer(rename=True), Intent(renames=True)),
    # new or added clips of a topic or of the talk are best_talk's, an edit whatever the flags say
    (answer(subject="x", subject_is="topic", clips="new"), Intent(edit=True, by_talk="new")),
    (
        answer(subject_is="talk", clips="add", advice=True),
        Intent(edit=True, by_talk="add", adds=True),
    ),
    (
        answer(subject_is="topic", clips="new", target_seconds=120),
        Intent(120, edit=True, by_talk="new"),
    ),
    # ... what else the message asks for stays read (a second request was lost)
    (
        answer(subject_is="topic", clips="new", output=True, color=True, rename=True),
        Intent(edit=True, output=True, color=True, renames=True, by_talk="new"),
    ),
    (
        answer(subject_is="topic", clips="add", remove=True, pauses="every_pause"),
        Intent(edit=True, remove=True, every_pause=True, by_talk="add", adds=True),
    ),
    # ... not what one has to see, how good the clips are, one thing pointed at, or a choice of
    # the clips already there
    (answer(subject_is="event", clips="new"), Intent()),
    (answer(subject_is="quality", clips="new", target_seconds=120), Intent(120)),
    (answer(subject_is="none", clips="new"), Intent()),
    (answer(subject_is="topic", clips="add_one", edit=True), Intent(edit=True, adds=True)),
    (answer(subject_is="topic", clips="kept", edit=True), Intent(edit=True, keeps=True)),
    # ... but they are clips asked in, or only some of those there kept, whatever the subject
    # (#1855); a reply that names none is no add
    (answer(subject_is="event", clips="add_one", edit=True), Intent(edit=True, adds=True)),
    (answer(subject_is="event", clips="add"), Intent(adds=True)),
    (answer(subject_is="event", clips="kept", edit=True), Intent(edit=True, keeps=True)),
    (answer(clips="none", edit=True, length_direction="shorter"), Intent(edit=True, shorter=True)),
    # the export settings it names (#1855), sorted, whatever their values (#2278); none when
    # every one is none, as schema 9's empty list
    (
        answer(output=True, settings=named(vertical="on", captions="off")),
        Intent(output=True, settings=("captions", "vertical")),
    ),
    (
        answer(output=True, settings=named(transition="cut")),
        Intent(output=True, settings=("transition",)),
    ),
    (answer(output=True, settings=named()), Intent(output=True)),
    (answer(output=True, settings=named(transition="none")), Intent(output=True)),
    (answer(other=True, edit=True), Intent(edit=True)),  # other is the Reading's (#2278)
    (answer(subject_is="topic", clips="none", advice=True), Intent(advice=True)),
    # a shorter or longer length with no amount (#1833)
    (answer(length_direction="shorter", edit=True), Intent(edit=True, shorter=True)),
    (answer(length_direction="longer"), Intent(longer=True)),
    (answer(length_direction="none"), Intent()),
]
INVALID = [
    None,
    [],
    "{}",
    without("v"),
    {**answer(), "ids": ["m3"]},  # a field of another schema
    {**answer(), "length_change_seconds": 30},  # nor of an earlier one
    answer(v=INTENT_VERSION - 1),  # an older version
    answer(v=INTENT_VERSION + 1),
    answer(v=True),
    answer(v="2"),
    answer(edit=1),  # flags are true or false
    answer(edit="true"),
    answer(dialogue=None),
    answer(color=None),
    answer(output=1),
    answer(rename="yes"),
    answer(length_bound="under"),  # not one of the choices
    answer(length_bound=None),
    answer(length_bound="between"),  # code's, not the model's
    answer(change_from="middle"),
    answer(range_action="trim"),
    answer(pauses="all"),
    answer(pauses="dead_air", pauses_clips="some"),
    answer(length_direction="less"),  # #1833
    answer(length_direction=None),
    answer(length_direction=True),
    # an object of all six settings, each with one of its values (#2278)
    answer(settings=["vertical"]),  # schema 9's list
    answer(settings="vertical"),
    answer(settings=None),
    answer(settings=True),
    answer(settings={}),
    answer(settings={"vertical": "on"}),  # the named ones only: every one is in every reply
    answer(settings={k: v for k, v in named().items() if k != "loudnorm"}),  # one missing
    answer(settings=named(portrait="on")),  # not one of them
    answer(settings=named(vertical=True)),
    answer(settings=named(vertical="fade")),  # another setting's value
    answer(settings=named(transition="on")),
    answer(settings=named(vertical=None)),
    answer(settings=named(captions=["on"])),
    answer(other="yes"),  # true or false
    answer(other=1),
    answer(other=None),
    answer(target_seconds="90"),
    answer(target_seconds=True),
    answer(target_seconds=0),  # no length: null
    answer(target_seconds=-30),
    answer(target_seconds=float("nan")),
    answer(target_seconds=float("inf")),
    answer(change_seconds="30"),
    answer(change_seconds=True),
    answer(change_seconds=float("nan")),
    answer(max_seconds="180"),
    answer(change_factor=float("inf")),
    answer(clip_seconds=False),
    answer(range_from="1:00", range_to=90, range_action="cut"),
]


@pytest.mark.parametrize(("raw", "want"), PARSED)
def test_a_valid_reply_is_an_intent(raw: dict[str, Any], want: Intent) -> None:
    assert parse(raw) == dataclasses.replace(want, unread=nulls(raw, want))


@pytest.mark.parametrize("raw", INVALID)
def test_anything_else_is_no_reading(raw: Any) -> None:
    assert parse(raw) is None


@pytest.mark.parametrize("name", intent_reader.FIELDS[1:])
def test_a_field_left_out_is_unread_not_a_failed_reading(name: str) -> None:
    """A hosted model without a schema may drop a field: the reading stands, the field is
    marked unread for the merge (#1787)."""
    got = parse(without(name))
    also = {"by_talk"} if name in ("subject_is", "clips") else set()  # the role read from both
    assert got is not None and got.unread == tuple(sorted({name, *NULLS, *also}))
    assert parse(answer()) == Intent(unread=NULLS)
    json.dumps(dataclasses.asdict(got))  # the evals write intents as JSON


def test_a_reply_of_only_the_version_reads_nothing() -> None:
    got = parse({"v": INTENT_VERSION})
    assert got is not None and got.unread == tuple(sorted((*intent_reader.FIELDS[1:], "by_talk")))
    regex = Intent.from_regex("make it vertical, about 2 minutes")
    assert intent.merge(regex, got) == regex


def test_the_schema_requires_every_field_and_no_other() -> None:
    want = {
        "v",
        "target_seconds",
        "max_seconds",
        "length_bound",
        "change_seconds",
        "change_factor",
        "change_from",
        "length_direction",
        "clip_seconds",
        "range_action",
        "range_from",
        "range_to",
        "pauses",
        "pauses_clips",
        *FLAGS,
        "settings",
        "subject",
        "subject_is",
        "clips",
        "other",
    }
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"]) == want
    assert INTENT_VERSION == 10 and intent_reader.FIELDS[-1] == "other"
    assert "other" not in FLAGS  # Intent has no field for it
    assert {"output", "rename"} <= set(FLAGS)
    props = SCHEMA["properties"]
    assert props["length_bound"]["enum"] == ["about", "at_most", "at_least", "exactly"]
    assert props["change_from"]["enum"] == ["any", "start", "end"]
    assert props["range_action"]["enum"] == ["none", "keep", "cut"]
    assert props["pauses"]["enum"] == ["none", "dead_air", "every_pause"]
    assert props["pauses_clips"]["enum"] == ["none", "all", "named"]
    assert props["length_direction"]["enum"] == ["none", "shorter", "longer"]
    assert props["subject_is"]["enum"] == ["none", "topic", "talk", "event", "quality"]
    assert props["clips"]["enum"] == ["none", "new", "add", "add_one", "kept"]
    settings = props["settings"]
    assert settings["type"] == "object" and settings["additionalProperties"] is False
    # every setting in every reply, none when not named: Anthropic's structured output makes
    # every property of an object required, so this is its form too
    assert settings["required"] == list(settings["properties"])
    assert {k: v["enum"] for k, v in settings["properties"].items()} == {
        "vertical": ["none", "on", "off"],
        "captions": ["none", "on", "off"],
        "loudnorm": ["none", "on", "off"],
        "transition": ["none", "fade", "cut"],
        "smart_tail": ["none", "on", "off"],
        "speech_aware": ["none", "on", "off"],
    }
    assert providers.structured_schema(SCHEMA) == SCHEMA
    assert props["other"] == {"type": "boolean"}
    assert props["v"]["enum"] == [INTENT_VERSION] and INTENT_VERSION == 10
    assert SCHEMA["additionalProperties"] is False


def test_every_example_and_the_json_only_shape_are_valid_replies() -> None:
    """The prompt's examples and the JSON-only shape carry the current version, so a model
    that copies them gives a reading (a "v" of another version would fail every one). The
    examples show pauses_clips only where it is not none (#1462); the shape shows every field."""
    examples = [
        json.loads(line.split(" -> ", 1)[1])
        for line in PROMPT.splitlines()
        if line.startswith('"') and " -> {" in line
    ]
    assert len(examples) >= 10
    shape = json.loads(JSON_ONLY.split("shape: ", 1)[1])
    assert set(shape) == set(intent_reader.FIELDS)
    for reply in [*examples, shape]:
        assert reply["v"] == INTENT_VERSION and parse(reply) is not None
        assert set(intent_reader.FIELDS) - set(reply) <= {"pauses_clips"}
        assert reply is shape or reply.get("pauses_clips") != "none"


def test_no_example_of_the_reader_is_a_bench_case_message() -> None:
    """The bench measures reading, not memory: no example message of the reader's prompt equals
    a message of a case in tests/fixtures/chat_eval/cases.json (its own or an earlier turn's),
    lowercased with the whitespace collapsed."""

    def norm(text: str) -> str:
        return " ".join(text.lower().split())

    path = Path(__file__).parent / "fixtures" / "chat_eval" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    said = {norm(c["message"]) for c in cases} | {
        norm(t["user"]) for c in cases for t in c.get("prior", [])
    }
    examples = [
        norm(line.split(" -> ", 1)[0].strip('"'))
        for line in intent_reader.PROMPT.split("Examples:\n", 1)[1].splitlines()
        if " -> " in line
    ]
    assert len(examples) >= 20
    # a phrase quoted in a field line teaches as an example does: two words or more
    quoted = [
        norm(q)
        for line in intent_reader.PROMPT.splitlines()
        for q in re.findall(r'"([^"]+)"', line)
        if len(q.split()) >= 2
    ]
    assert len(quoted) >= 50
    assert {x for x in examples + quoted if x in said} == set()


def test_the_prompt_asks_for_no_middle_of_a_span() -> None:
    """The owner's rule: the model copies both ends of a span, code decides (#1787)."""
    lowered = PROMPT.lower()
    assert "middle" not in lowered and "midpoint" not in lowered
    assert "max_seconds" in PROMPT and "change_factor" in PROMPT


def test_the_direction_line_leaves_a_length_to_stay_under_at_most() -> None:
    """#1833: "under N" read as shorter with about cost the local model its at_most, so the
    direction line names such a length none and sends it to its target and bound; both come
    before the direction in the schema and the prompt."""
    lines = [line for line in PROMPT.splitlines() if line.startswith("- ")]
    direction = next(line for line in lines if line.startswith("- length_direction:"))
    assert "under or within" in direction and "is none too" in direction
    assert "target_seconds" in direction and "length_bound at_most" in direction
    bound = next(i for i, line in enumerate(lines) if line.startswith("- length_bound:"))
    assert bound < lines.index(direction)
    assert intent_reader.FIELDS.index("length_bound") < intent_reader.FIELDS.index(
        "length_direction"
    )


# -- the merge: the model's numbers and roles, a flag either sets, the regexes without one -----

UNREAD_LENGTH = ("target_seconds",)
UNREAD_CHANGE = ("change_seconds",)

MERGED = [
    # no reading: the regexes' as it is, their bound too
    (Intent(target_seconds=60, edit=True), None, Intent(target_seconds=60, edit=True)),
    (Intent(60, length_bound=AT_MOST), None, Intent(60, length_bound=AT_MOST)),
    # the model's length and bound decide (#1478), its window too (#1787)
    (Intent(target_seconds=60), Intent(target_seconds=90), Intent(target_seconds=90)),
    (Intent(60, length_bound=AT_MOST), Intent(60), Intent(60)),
    (Intent(60), Intent(60, length_bound=AT_LEAST), Intent(60, length_bound=AT_LEAST)),
    (Intent(60, length_bound=AT_MOST), Intent(edit=True), Intent(edit=True)),
    (
        Intent(180),
        Intent(120, max_seconds=180, length_bound=BETWEEN),
        Intent(120, max_seconds=180, length_bound=BETWEEN),
    ),
    # ... a window it gave stays even if its reply left the bound out
    (
        Intent(),
        Intent(120, max_seconds=180, length_bound=BETWEEN, unread=("length_bound",)),
        Intent(120, max_seconds=180, length_bound=BETWEEN),
    ),
    # ... but not when its reply left the length out
    (Intent(60, edit=True), Intent(unread=UNREAD_LENGTH), Intent(60, edit=True)),
    # ... nor the bound: "under 2 minutes" read with no bound stays at most (#1787)
    (
        Intent(120, length_bound=AT_MOST),
        Intent(120, unread=("length_bound",)),
        Intent(120, length_bound=AT_MOST),
    ),
    # the model fills a length the regexes did not find
    (Intent(), Intent(target_seconds=90, edit=True), Intent(target_seconds=90, edit=True)),
    # a model's false never undoes a regex flag that fired; a mix is the model's alone (#1478)
    (Intent(mix=True, dialogue=True), Intent(), Intent(dialogue=True)),
    (Intent(color=True), Intent(), Intent(color=True)),
    (Intent(), Intent(color=True), Intent(color=True)),
    (Intent(), Intent(mix=True, dialogue=True), Intent(mix=True, dialogue=True)),
    (Intent(), Intent(advice=True), Intent(advice=True)),
    # the model may unlock removal; its clear alone is clear_model, which opens no guard
    (
        Intent(edit=True),
        Intent(remove=True, clear=True),
        Intent(edit=True, remove=True, clear_model=True),
    ),
    (Intent(clear=True), Intent(clear=True), Intent(clear=True)),
    (Intent(clear=True), Intent(), Intent(clear=True)),
    # not on time taken off: an English trim, or a range the model read (#1787)
    (
        Intent(trim_excluded=True),
        Intent(remove=True, clear=True),
        Intent(trim_excluded=True),
    ),
    (
        Intent(),
        Intent(remove=True, clear=True, cut_range=(60, 90), trims_time=True, names_part=True),
        Intent(cut_range=(60, 90), trims_time=True, names_part=True),
    ),
    # an export setting is either's, like color: "turn off smart tails" still sets one
    (Intent(output=True), Intent(), Intent(output=True)),
    (Intent(), Intent(output=True), Intent(output=True)),
    # the roles: the model's value stands, its "none" too (#1787)
    (Intent(renames=True), Intent(), Intent()),
    (Intent(), Intent(by_talk="new"), Intent(by_talk="new")),
    (Intent(), Intent(by_talk="add"), Intent(by_talk="add")),
    # ... added to a sequence the message clears, whoever read that: a new edit
    (
        Intent(),
        Intent(clear=True, by_talk="add"),
        Intent(clear_model=True, by_talk="new"),
    ),
    (Intent(clear=True), Intent(by_talk="add"), Intent(clear=True, by_talk="new")),
    # ... but not where the model's clear does not count
    (
        Intent(trim_excluded=True),
        Intent(clear=True, by_talk="add"),
        Intent(trim_excluded=True, by_talk="add"),
    ),
    (Intent(tightens=True), Intent(every_pause=True), Intent(every_pause=True)),
    # which clips are the model's alone (#1462): none beside the regexes' pauses
    (
        Intent(tightens=True),
        Intent(tightens=True, pauses_clips="all"),
        Intent(tightens=True, pauses_clips="all"),
    ),
    (Intent(tightens=True), Intent(pauses_clips="all", unread=("pauses",)), Intent(tightens=True)),
    (Intent(clip_seconds=5), Intent(), Intent()),
    (Intent(keep_range=(120, 180)), Intent(), Intent()),
    (Intent(), Intent(keep_range=(60, 90)), Intent(keep_range=(60, 90))),
    # ... and the regexes' where its reply left the role out
    (
        Intent(output=True, renames=True, tightens=True, clip_seconds=5),
        Intent(unread=("clip_seconds", "output", "pauses", "rename")),
        Intent(output=True, renames=True, tightens=True, clip_seconds=5),
    ),
    (
        Intent(keep_range=(120, 180), names_part=True),
        Intent(unread=("change_seconds", "range_action")),
        Intent(keep_range=(120, 180), names_part=True),
    ),
    # trims_time is either's: the model reads no time taken off without an amount
    (Intent(trims_time=True), Intent(remove=True), Intent(remove=True, trims_time=True)),
    # the names of a part: the model's when it read a change or a range
    (Intent(names_part=True), Intent(target_seconds=150), Intent(target_seconds=150)),
    # a change to the length (#1787): the model's stands and takes a length's place
    (Intent(length_change=30), Intent(length_change=60), Intent(length_change=60)),
    (Intent(target_seconds=120), Intent(length_change=30), Intent(length_change=30)),
    (Intent(), Intent(target_seconds=279.5, length_change=30), Intent(length_change=30)),
    (Intent(length_change=30), Intent(edit=True), Intent(edit=True)),
    # ... the regexes' where a reply with no number left the change out (#1749)
    (
        Intent(length_change=30),
        Intent(edit=True, unread=UNREAD_CHANGE),
        Intent(edit=True, length_change=30),
    ),
    # a cut of time: the model's, where it comes off too
    (
        Intent(cut_seconds=30, trims_time=True),
        Intent(cut_seconds=40, cut_from="end", trims_time=True, names_part=True),
        Intent(cut_seconds=40, cut_from="end", trims_time=True, names_part=True),
    ),
    # a share of the length: it takes a length's place, a change takes its
    (Intent(target_seconds=120), Intent(change_factor=0.5), Intent(change_factor=0.5)),
    (Intent(), Intent(change_factor=0.5, length_change=30), Intent(length_change=30)),
    # a target that is only the change's size ("30 Sekunden länger": 30 and 30): the change
    (Intent(), Intent(target_seconds=30, length_change=30), Intent(length_change=30)),
    (
        Intent(),
        Intent(target_seconds=60, cut_seconds=60, trims_time=True),
        Intent(cut_seconds=60, trims_time=True),
    ),
    # a shorter length with no amount is either's, like a flag: the model's none or longer
    # never undoes the regexes' (#1833); a longer one is the model's, its none too
    (Intent(), Intent(shorter=True), Intent(shorter=True)),
    (Intent(shorter=True), Intent(), Intent(shorter=True)),
    (Intent(shorter=True), Intent(longer=True), Intent(shorter=True, longer=True)),
    (Intent(), Intent(longer=True), Intent(longer=True)),
    (Intent(longer=True), Intent(), Intent()),
    (Intent(longer=True), Intent(unread=("length_direction",)), Intent(longer=True)),
    (Intent(shorter=True), Intent(shorter=True), Intent(shorter=True)),
    (Intent(shorter=True), Intent(unread=("length_direction",)), Intent(shorter=True)),
    (Intent(), Intent(unread=("length_direction",)), Intent()),
    (Intent(shorter=True), None, Intent(shorter=True)),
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
def test_the_merge_takes_the_models_numbers_and_roles_and_either_readings_flags(
    regex: Intent, model: Intent | None, want: Intent
) -> None:
    assert intent.merge(regex, model) == want


def merged(text: str, **fields: Any) -> Intent:
    """``text`` read by the regexes merged with a model's reply of ``fields``."""
    model = parse(answer(**fields))
    assert model is not None
    return intent.merge(Intent.from_regex(text), model)


def test_a_null_number_is_unread_and_the_regexes_length_and_bound_stand() -> None:
    """The model wins a number only with a number (#1787): a null length, even with the default
    "about", keeps the regexes' length and bound."""
    got = merged("make it at least 2 minutes long", length_bound="about", edit=True)
    assert (got.target_seconds, got.length_bound) == (120, AT_LEAST)
    # a number the model gives still wins, its bound too
    got = merged("make it at least 2 minutes long", target_seconds=90, edit=True)
    assert (got.target_seconds, got.length_bound) == (90, "about")
    # a range's times go with its range_action: the model's "none" still stands
    assert {"range_from", "range_to"}.isdisjoint(NULLS)
    assert merged("just keep 0:30 to 1:10", edit=True).keep_range is None


def test_a_null_length_does_not_keep_a_length_over_a_change_or_a_share() -> None:
    """A change or a share the model gave still takes the place of the length the regexes
    read, with the other numbers null; "trim the first 5 minutes" names no length to the
    regexes either."""
    got = merged("make it 30 seconds less", change_seconds=-30, change_from="end", edit=True)
    assert got.target_seconds is None and (got.cut_seconds, got.cut_from) == (30, "end")
    got = merged("trim the first 5 minutes", change_seconds=-300, change_from="start", edit=True)
    assert got.target_seconds is None and (got.cut_seconds, got.cut_from) == (300, "start")
    model = parse(answer(change_factor=0.5, edit=True))
    assert model is not None
    got = intent.merge(Intent(120, length_bound=AT_MOST), model)
    assert (got.target_seconds, got.change_factor, got.length_bound) == (None, 0.5, "about")


@pytest.mark.parametrize("text", ["make it 30 seconds less", "I need 30 seconds gone"])
def test_a_cut_the_model_gave_takes_the_place_of_the_regexes_length(text: str) -> None:
    """The regexes read 30 as a length; the model's -30 with a null length is a cut of 30, not
    a cut to 30 s too (#1787)."""
    assert Intent.from_regex(text).target_seconds == 30
    got = merged(text, change_seconds=-30, edit=True)
    assert (got.target_seconds, got.cut_seconds, got.length_bound) == (None, 30, "about")


def test_a_longer_change_the_model_gave_takes_the_place_of_the_regexes_bound() -> None:
    got = merged("make it at least 2 minutes long", change_seconds=30, edit=True)
    assert (got.target_seconds, got.length_change, got.length_bound) == (None, 30, "about")


def test_a_regexes_cut_keeps_the_regexes_length_when_the_model_gave_no_change() -> None:
    model = parse(without("change_seconds", edit=True))
    assert model is not None
    got = intent.merge(Intent(120, cut_seconds=30), model)
    assert (got.target_seconds, got.cut_seconds) == (120, 30)
    # the model's own length of another size stands beside its cut
    got = merged("cut 40 seconds, it should be 2 minutes", target_seconds=120, change_seconds=-40)
    assert (got.target_seconds, got.cut_seconds) == (120, 40)


@pytest.mark.parametrize("text", ["mach es etwas kürzer", "hazlo un poco más corto"])
def test_a_shorter_edit_asked_in_another_language_is_the_models(text: str) -> None:
    """The regexes read "shorter" in English only; the model's reading in any language (#1833)."""
    assert not Intent.from_regex(text).shorter
    got = merged(text, length_direction="shorter", edit=True)
    assert got.shorter and not got.longer
    assert merged(text, length_direction="longer", edit=True).longer


def test_an_english_shorter_stands_whatever_the_model_read() -> None:
    """Either sets it (#1833): no reading, a reply that left it out, none or longer."""
    text = "make it a bit shorter"
    assert intent.merge(Intent.from_regex(text), None).shorter  # no reading
    model = parse(without("length_direction", edit=True))  # the reply left it out
    assert model is not None and intent.merge(Intent.from_regex(text), model).shorter
    assert merged(text, edit=True).shorter  # the model read none
    got = merged(text, length_direction="longer", edit=True)
    assert got.shorter and got.longer


def test_a_range_the_model_read_with_a_null_change_names_a_part() -> None:
    fields = {"range_action": "cut", "range_from": 180, "range_to": 200, "edit": True}
    got = merged("supprime le passage de 3:00 à 3:20", **fields)  # invented
    assert got.cut_range == (180, 200) and got.names_part is True


def test_an_export_setting_turned_off_is_still_one() -> None:
    """Either reading sets it (#1787): the model's false does not undo the regexes' setting."""
    got = merged("turn off smart tails and cut it to 60 s", target_seconds=60, edit=True)
    assert got.output is True and got.target_seconds == 60
    assert "smart tails" in PROMPT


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
def test_without_a_reading_a_place_a_change_or_a_clip_length_is_no_length(text: str) -> None:
    regex = Intent.from_regex(text)
    assert regex.target_seconds is None and intent.excludes_length(text)
    assert intent.merge(regex, None).target_seconds is None


@pytest.mark.parametrize(
    ("text", "removes"),
    [
        # a removal in another language: the model's counts (invented)
        ("fais une vidéo de 3 minutes", True),
        ("lösche den Clip bei 1:30", True),
        ("per favore, rendilo di 2 min", True),
        # English time taken off: the model's removal does not count
        ("trim the first 5 minutes", False),
        ("cut 2 minutes from the intro", False),
        ("make it 30 s longer", False),
        ("make each clip about 5 s and the whole video 2 minutes", False),
        # an English removal: the regexes' own
        ("remove the clip at 3:00", True),
        ("start over and build a 45 second reel", True),
    ],
)
def test_the_models_length_stands_and_an_english_trim_blocks_only_its_removal(
    text: str, removes: bool
) -> None:
    """With a reading the model's length stands, also where an English rule set the message's
    lengths aside (#1787: no veto); ``trim_excluded`` still holds its removal back."""
    merged = intent.merge(
        Intent.from_regex(text), Intent(target_seconds=77, edit=True, remove=True)
    )
    assert merged.target_seconds == 77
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
    regex = Intent.from_regex(text)
    merged = intent.merge(regex, Intent(edit=True, remove=True, clear=True))
    assert merged.remove is removes
    # its clear never opens the guard against removing every clip (#1787)
    assert merged.clear is regex.clear is False
    assert merged.clear_model is (removes and not regex.trim_excluded)


@pytest.mark.parametrize(
    ("text", "model", "pauses"),
    [
        # no amount: the model's pauses stand, of every clip or the ones named
        ("tighten it", Intent(tightens=True, pauses_clips="all"), "all"),
        ("tighten clip 2", Intent(tightens=True, pauses_clips="named"), "named"),
        # time taken off is the tighten's amount: a shorten, not the pauses (#1462)
        ("tighten it by 20 seconds", Intent(cut_seconds=20, tightens=True), None),
        ("tighten it by 20 seconds", Intent(length_change=-20, tightens=True), None),
        ("tighten clip 2 by 10 seconds", Intent(cut_seconds=10, tightens=True), None),
        ("straffe es um ein Drittel", Intent(change_factor=0.67, every_pause=True), None),
        # a length asked besides: two asks, the pauses stay
        (
            "cut the dead air and make it 60 seconds",
            Intent(target_seconds=60, tightens=True),
            "all",
        ),
        ("cut the dead air, make it 30 s longer", Intent(length_change=30, tightens=True), "all"),
    ],
)
def test_time_taken_off_reads_a_tighten_as_a_shorten(
    text: str, model: Intent, pauses: str | None
) -> None:
    """A tighten with an amount took the pauses out instead of the time ("tighten it by 20
    seconds": 4 of 8 chat turns, #1462): with time taken off the pauses are the regexes' (none
    in these), as :func:`intent.tightens` reads them; a length asked keeps the model's."""
    model = dataclasses.replace(model, edit=True, pauses_clips=model.pauses_clips or "all")
    merged = intent.merge(Intent.from_regex(text), model)
    assert (merged.tightens or merged.every_pause) is (pauses is not None)
    assert merged.pauses_clips == pauses


@pytest.mark.parametrize(
    "text",
    [
        "cut out 1:00 to 1:30",  # invented
        "schneide 0:20 bis 0:50 heraus",
    ],
)
def test_a_cut_range_the_model_read_blocks_its_removal(text: str) -> None:
    """v4 read "cut out X to Y" as a removal; the model's range takes time off (#1787), and the
    regexes' removal no longer counts beside it either (#1462)."""
    model = Intent(edit=True, remove=True, cut_range=(60.0, 90.0), trims_time=True)
    merged = intent.merge(Intent.from_regex(text), model)
    assert merged.cut_range == (60.0, 90.0) and not merged.clear_model
    assert merged.remove is False


# -- the regexes are the fallback, frozen (#1749): beside a reading they only switch a flag on ---


def test_a_null_beside_a_number_the_model_gave_is_none() -> None:
    """#1749: the regexes read a statement of the length as a target; the model's clip length
    with a null target is no target. Before, the null was unread and the regexes' 120 stood."""
    text = "the video is 2 minutes long, make the first clip 30 s"
    assert Intent.from_regex(text).target_seconds == 120
    model = parse(answer(clip_seconds=30, edit=True))
    assert model is not None and model.unread == ()
    got = intent.merge(Intent.from_regex(text), model)
    assert (got.target_seconds, got.clip_seconds, got.length_bound) == (None, 30, "about")


def test_both_lengths_the_model_gave_stand() -> None:
    """#1740: a clip's length and the whole video's in one message; the regexes read the clip."""
    text = "make the first clip 30 seconds and the whole video 2 minutes"
    got = merged(text, clip_seconds=30, target_seconds=120, edit=True)
    assert (got.target_seconds, got.clip_seconds) == (120, 30)


@pytest.mark.parametrize(
    ("text", "target", "bound"),
    [("no shorter than a minute", 60, AT_LEAST), ("keep it under 90 seconds", 90, AT_MOST)],
)
def test_a_reply_with_no_number_still_keeps_the_regexes_length(
    text: str, target: float, bound: str
) -> None:
    """The rescue the rule keeps (D6): a reply with no number at all leaves the regexes'."""
    got = merged(text, edit=True)
    assert (got.target_seconds, got.length_bound) == (target, bound)


@pytest.mark.parametrize(
    ("text", "fields", "role", "want"),
    [
        ("trim the first 5 minutes", {"change_seconds": 0}, "cut_seconds", 300),
        ("make each clip 5 s", {"clip_seconds": 0}, "clip_seconds", 5),
    ],
)
def test_a_number_code_drops_is_unread_as_a_null_is(
    text: str, fields: dict[str, Any], role: str, want: float
) -> None:
    """F4 of #1998: a reply with no number but a change of 0 (or a clip of 0 s, a factor of 1)
    gets the rescue a null gets. Before, the model's empty value took the regexes' number away."""
    model = parse(answer(edit=True, **fields))
    assert model is not None and set(fields) <= set(model.unread)
    assert getattr(intent.merge(Intent.from_regex(text), model), role) == want


def test_an_add_is_the_models_reading_of_the_clips() -> None:
    """#1855: the English words read "add" in a negated ask; the model's clips decide, the
    regexes' only when the reply left ``clips`` out."""
    text = "make it shorter, I didn't ask you to add clips"
    assert Intent.from_regex(text).adds
    assert not merged(text, length_direction="shorter", edit=True).adds
    model = parse(without("clips", length_direction="shorter", edit=True))
    assert model is not None and intent.merge(Intent.from_regex(text), model).adds
    assert intent.merge(Intent.from_regex(text), None).adds  # no reading: the regexes' whole
    # an add in another language, which the English words do not read
    german = "mach es kürzer, aber nimm das Tor wieder rein"
    assert not Intent.from_regex(german).adds
    got = merged(german, subject_is="event", clips="add_one", edit=True, length_direction="shorter")
    assert got.adds and not got.keeps


def test_clips_kept_are_the_models_alone() -> None:
    """#1855: "keep only the kills" keeps some of the clips there (the half-removed guard)."""
    assert not Intent.from_regex("keep only the kills").keeps
    assert merged("keep only the kills", subject_is="event", clips="kept", edit=True).keeps
    assert not merged("keep only the kills", edit=True).keeps


@pytest.mark.parametrize(
    ("text", "settings", "want"),
    [
        # the model's names, and the regexes' beside them
        ("vertical, and level the sound", ["vertical"], ("loudnorm", "vertical")),
        ("make it vertical", ["vertical"], ("vertical",)),
        # in another language the regexes name none; the model does
        ("mach es hochkant mit Untertiteln", ["vertical", "captions"], ("captions", "vertical")),
        # none named by the model (a platform, the settings as a whole): nothing left out
        ("vertical, and level the sound", [], None),
        ("export it for tiktok", [], None),
        # a platform or the settings as a whole name every one in English: nothing left out,
        # though the model names vertical for it
        ("export it for tiktok", ["vertical"], tuple(sorted(intent_reader.SETTINGS))),
        (
            "vertical, and use the best export settings",
            ["vertical"],
            tuple(sorted(intent_reader.SETTINGS)),
        ),
    ],
)
def test_the_settings_named_are_the_models_and_the_regexes_only_add(
    text: str, settings: list[str], want: tuple[str, ...] | None
) -> None:
    on = named(**dict.fromkeys(settings, "on"))
    got = merged(text, output=True, edit=True, settings=on)
    assert got.settings == want


def test_settings_a_reply_left_out_are_the_regexes() -> None:
    text = "vertical, and level the sound"
    model = parse(without("settings", output=True, edit=True))
    assert model is not None and "settings" in model.unread
    assert intent.merge(Intent.from_regex(text), model).settings == ("loudnorm", "vertical")


def test_the_regexes_switch_flags_on_beside_a_reading_with_numbers() -> None:
    """A flag the model missed is still the regexes' (remove, output, dialogue)."""
    text = "don't remove the intro, remove the outro, and make it 60 s"
    assert Intent.from_regex(text).remove
    assert merged(text, target_seconds=60, edit=True).remove
    got = merged("add a fade between the clips and make it 60 s", target_seconds=60, edit=True)
    assert got.output and got.target_seconds == 60
    regex = Intent(dialogue=True, output=True, color=True, remove=True, advice=True)
    got = intent.merge(regex, Intent(clip_seconds=5))
    assert got.dialogue and got.output and got.color and got.remove and got.advice


def test_a_part_the_regexes_read_does_not_stand_beside_the_models_numbers() -> None:
    """#1807: "only" read as naming a part; the model's window names none."""
    text = "make it only 2 to 3 minutes"
    assert Intent.from_regex(text).names_part
    got = merged(text, target_seconds=120, max_seconds=180, edit=True)
    assert not got.names_part
    assert (got.target_seconds, got.max_seconds, got.length_bound) == (120, 180, BETWEEN)


def test_time_taken_off_goes_with_the_numbers() -> None:
    """``trims_time`` is the model's once it gave a number; with none, the regexes' stands
    ("trim it a bit" has no amount for the model to give)."""
    regex = Intent(trims_time=True)
    assert not intent.merge(regex, Intent(target_seconds=120, edit=True)).trims_time
    assert intent.merge(regex, Intent(edit=True)).trims_time
    got = intent.merge(regex, Intent(cut_seconds=20, trims_time=True))
    assert got.trims_time and got.cut_seconds == 20


@pytest.mark.parametrize(
    ("text", "span"),
    [
        ("cut out 1:00 to 1:30", (60.0, 90.0)),
        ("delete the section between 0:20 and 0:35", (20, 35)),
    ],
)
def test_a_regex_removal_does_not_count_beside_a_range_the_model_read(
    text: str, span: tuple[float, float]
) -> None:
    """#1462: the regexes read a removal; the model reads a range and no removal. Before, the
    regexes' removal unlocked the removal guard."""
    assert Intent.from_regex(text).remove
    got = merged(text, range_action="cut", range_from=span[0], range_to=span[1], edit=True)
    assert got.cut_range == span and got.remove is False
    # a clear the regexes read does not count beside a range either
    got = intent.merge(Intent(clear=True, remove=True), Intent(keep_range=(60.0, 90.0)))
    assert not (got.clear or got.remove or got.clear_model)


def test_a_removal_beside_a_range_does_not_count_either() -> None:
    """The known cost of the range veto (measured in intent_eval, kept by the owner's rule):
    a message that asks for a removal and a range cut loses its removal, the regexes' and the
    model's alike."""
    text = "remove clip 2 and cut 1:00 to 1:30"
    assert Intent.from_regex(text).remove
    fields = {"range_action": "cut", "range_from": 60, "range_to": 90, "remove": True}
    got = merged(text, edit=True, **fields)
    assert got.cut_range == (60, 90) and got.remove is False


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
    assert got == Intent(target_seconds=90.0, edit=True)  # a number given: its nulls are none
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
    got = IntentReader(fake).read("alterna las tomas con algo de charla")
    assert got == Intent(mix=True, unread=NULLS)
    (sent,) = fake.requests
    assert sent["schema"] is None
    assert sent["messages"][0]["content"] == PROMPT + JSON_ONLY


def test_a_thinking_models_reasoning_field_is_read_when_its_text_is_empty() -> None:
    fake = FakeProvider([Reply("", reasoning=json.dumps(answer(edit=True)))])
    assert IntentReader(fake).read("rends-le plus court") == Intent(edit=True, unread=NULLS)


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


ADD = {"subject_is": "topic", "clips": "add", "edit": True}  # clips to add about a subject
# a message, whether it wants one particular thing in, and the reading that stands
ONE_OR_MORE = [
    ("add the old rival theory", True, None),
    ("füg die Geschichte mit dem Hund noch ein", True, None),
    ("añade la parte en la que habla de su abuela", True, None),
    ("犬が逃げた話も入れて", True, None),
    ("add more about the war", False, "add"),
    ("nimm noch mehr über ihre Arbeit dazu", False, "add"),
    ("ajoute d'autres moments où ils parlent de cuisine", False, "add"),
    ("仕事についての話をもっと足して", False, "add"),
]


@pytest.mark.parametrize(("text", "one", "by_talk"), ONE_OR_MORE, ids=[o[0] for o in ONE_OR_MORE])
def test_clips_to_add_are_asked_whether_they_are_one_thing(
    text: str, one: bool, by_talk: str | None
) -> None:
    """ "add the old rival theory" was read as more about the theory: best_talk added another
    conversation (#1870). One particular thing is found by the chat as before; the question is
    its own request, with only the message, as a field of the reading moved its other answers."""
    fake = FakeProvider(
        [reply(**ADD), Reply(json.dumps({"wants": "single" if one else "several"}))]
    )
    got = IntentReader(fake).read(text)
    assert got is not None and got.by_talk == by_talk and got.edit and not got.advice
    first, second = fake.requests
    assert first["schema"] == SCHEMA and second["schema"] == ONE_SCHEMA
    assert second["messages"] == [
        {"role": "system", "content": ONE_PROMPT},
        {"role": "user", "content": text},
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"subject_is": "topic", "clips": "new"},
        {"subject_is": "talk", "clips": "new"},
        {"subject_is": "event", "clips": "add"},
        {"subject_is": "topic", "clips": "add_one"},
        {"edit": True},
    ],
    ids=str,
)
def test_only_clips_to_add_about_a_subject_get_the_question(fields: dict[str, Any]) -> None:
    fake = FakeProvider([reply(**fields)])
    assert IntentReader(fake).read("x") is not None
    assert len(fake.requests) == 1


def _fail(_messages: Any) -> Reply:
    raise ProviderError("Ollama answered 500: boom")


@pytest.mark.parametrize(
    "second",
    [Reply("yes"), Reply(json.dumps({"wants": "one"})), Reply(json.dumps({})), _fail],
    ids=["no JSON", "other", "left out", "error"],
)
def test_without_an_answer_to_the_question_the_reading_stands(second: Any) -> None:
    fake = FakeProvider([reply(**ADD), second])
    got = IntentReader(fake).read("add the old rival theory")
    assert got is not None and got.by_talk == "add"


def test_a_reading_without_an_answer_to_the_question_is_not_cached() -> None:
    """F18 of #1967: a failed question cached "add", and the same message later went to
    best_talk alone without being asked."""
    fake = FakeProvider([reply(**ADD), _fail, reply(**ADD), Reply('{"wants":"single"}')])
    reader = IntentReader(fake)
    first = reader.read("add the old rival theory")
    assert first is not None and first.by_talk == "add"
    again = reader.read("add the old rival theory")
    assert again is not None and again.by_talk is None
    assert len(fake.requests) == 4


class _Cancellable(FakeProvider):
    """A fake that keeps each request's ``cancelled``, for a step that honours it."""

    def chat(self, messages: Any, **kw: Any) -> Reply:
        self.cancelled = kw.get("cancelled")
        return super().chat(messages, **kw)


def test_the_deadline_during_the_question_keeps_the_reading() -> None:
    """F19 of #1967: the two requests share the deadline; the first reading was lost when the
    question passed it. The question is answered only when it is given up (or after
    ``hold_s``, a named failure), so the deadline is what ends the read; the first request takes
    half the deadline, so a deadline of its own for the question ends the read 1.5 s later."""
    hold_s = 10.0
    given_up = threading.Event()

    def first(_messages: Any) -> Reply:
        time.sleep(1.5)  # a slow model: the clock the two requests share, not a wait for a thread
        return reply(**ADD)

    def second(_messages: Any) -> Reply:
        end = time.monotonic() + hold_s
        while time.monotonic() < end:
            if fake.cancelled is not None and fake.cancelled():
                given_up.set()
                raise providers.CancelledError("given up")
            time.sleep(0.02)
        return Reply('{"wants":"single"}')

    fake = _Cancellable([first, second, reply(**ADD), Reply('{"wants":"single"}')])
    reader = IntentReader(fake, deadline=3.0)
    t0 = time.monotonic()
    got = reader.read("add the old rival theory")
    assert time.monotonic() - t0 < 4.2, "the question had a deadline of its own"  # shared: 3 s
    assert given_up.wait(hold_s), f"the question was not given up within {hold_s:g} s"
    assert got is not None and got.by_talk == "add" and got.edit
    for worker in [t for t in threading.enumerate() if t.name == "assistant-intent"]:
        worker.join(hold_s)  # the given-up question ends without caching
        assert not worker.is_alive(), f"the given-up question still ran after {hold_s:g} s"
    assert reader.read("add the old rival theory").by_talk is None  # asked again


def test_a_provider_without_a_schema_is_asked_the_question_for_json_only() -> None:
    fake = FakeProvider(
        [Reply(json.dumps(answer(**ADD))), Reply('{"wants": "single"}')],
        caps=Capabilities(True, False),
    )
    got = IntentReader(fake).read("add that story about the flat tyre")
    assert got is not None and got.by_talk is None
    assert fake.requests[1]["schema"] is None
    assert fake.requests[1]["messages"][0]["content"] == ONE_PROMPT + ONE_JSON_ONLY


def test_the_answer_to_the_question_is_cached_with_the_reading() -> None:
    fake = FakeProvider([reply(**ADD), Reply('{"wants": "single"}')])
    reader = IntentReader(fake)
    assert reader.read("add the old rival theory") == reader.read("add the old rival theory")
    assert len(fake.requests) == 2


def test_a_reading_is_cached_per_model_and_text() -> None:
    fake = FakeProvider([reply(edit=True), reply(mix=True), reply(advice=True)])
    reader = IntentReader(fake)
    assert reader.read("rends-le plus court") == Intent(edit=True, unread=NULLS)
    assert reader.read("rends-le plus court") == Intent(edit=True, unread=NULLS)  # from the cache
    assert len(fake.requests) == 1
    assert reader.read("mélange un peu") == Intent(mix=True, unread=NULLS)  # another text
    other = FakeProvider([reply(advice=True)])
    other.model = "other-model"  # type: ignore[misc]
    assert IntentReader(other).read("rends-le plus court") == Intent(advice=True, unread=NULLS)
    assert len(fake.requests) == 2 and len(other.requests) == 1


@pytest.mark.parametrize(
    ("settings", "output"),
    [
        ({"captions": "off", "vertical": "on"}, {"vertical": True, "captions": False}),
        ({"transition": "cut", "captions": "on"}, {"captions": True, "transition": "cut"}),
        ({}, {}),
    ],
)
def test_the_reading_holds_each_setting_s_value_in_set_output_s_terms(
    settings: dict[str, str], output: dict[str, Any]
) -> None:
    """On true, off false, a transition as it is, in the order of set_output's fields; a setting
    read none is not named (#2278)."""
    reply = answer(output=True, settings=named(**settings), other=True)
    assert intent_reader.parse(reply) is not None
    got = intent_reader.reading_of(reply)
    assert got.output == output and list(got.output) == list(output) and got.other is True
    assert tuple(ops.OUTPUT_FIELDS) == intent_reader.SETTINGS


def test_settings_or_other_left_out_are_not_read() -> None:
    got = intent_reader.reading_of(without("settings", "other"))
    assert got.output is None and got.other is None
    assert intent_reader.reading_of(None) == intent_reader.Reading(None, None, None)


def test_the_reading_is_cached_and_kept_as_the_last() -> None:
    fake = FakeProvider([reply(edit=True, output=True, settings=named(captions="off"))])
    reader = IntentReader(fake)
    first = reader.read("ohne Untertitel")
    none = intent_reader.Subject(None, "none", "none")
    assert reader.last == (
        "ohne Untertitel",
        intent_reader.Reading(none, {"captions": False}, False),
    )
    hit = reader.last
    reader.last = None
    assert reader.read("ohne Untertitel") == first and reader.last == hit  # from the cache
    assert len(fake.requests) == 1
    key = next(k for k in intent_reader._CACHE if k[-1] == "ohne Untertitel")
    assert key[3] == 10


def test_a_reading_cached_under_another_version_is_not_used() -> None:
    fake = FakeProvider([reply(edit=True)])
    key = (fake.name, providers.endpoint(fake), fake.model, INTENT_VERSION - 1, "older one")
    intent_reader._CACHE[key] = (Intent(advice=True), intent_reader.Reading(None, {}, False))
    assert IntentReader(fake).read("older one") == Intent(edit=True, unread=NULLS)


def test_the_question_s_path_caches_the_reading_too() -> None:
    fake = FakeProvider([reply(**ADD, other=True), Reply('{"wants": "several"}')])
    reader = IntentReader(fake)
    reader.read("add more on the rival theory")
    hit = reader.last
    assert hit is not None and hit[1].other is True and hit[1].subject is not None
    assert reader.read("add more on the rival theory") is not None and reader.last == hit
    assert len(fake.requests) == 2


def test_the_examples_teach_an_off_value_and_other_true() -> None:
    shown = [
        json.loads(line.split(" -> ", 1)[1])
        for line in intent_reader.PROMPT.split("Examples:\n", 1)[1].splitlines()
    ]
    assert all(isinstance(x["settings"], dict) for x in shown)
    assert any("off" in x["settings"].values() for x in shown)
    assert any(x["other"] is True for x in shown) and all(parse(x) is not None for x in shown)


def test_an_invalid_reading_is_not_cached() -> None:
    fake = FakeProvider([Reply("no"), reply(edit=True)])
    reader = IntentReader(fake)
    assert reader.read("kürzer bitte") is None
    assert reader.read("kürzer bitte") == Intent(edit=True, unread=NULLS)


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
    # the model's clear alone: no guard opened, code's clear offered for the user to apply
    assert turn.status == "done" and turn.intent.clear_model and not turn.intent.clear
    events = turn.view()["events"]
    assert [e["kind"] for e in events] == ["proposal"]  # not the question above it
    assert events[0]["after"] == [] and "start over" in events[0]["summary"]
    [rebuild] = events[0]["suggestions"]
    assert rebuild["after"]  # the best moments that fit 20 s


def test_a_failed_reading_leaves_the_regexes_shorter() -> None:
    """#1833: a turn the model did not read keeps the English "shorter" of the regexes."""
    fake = FakeProvider([Reply("no"), Reply("Gut."), Reply("Gut.")])
    turn = run_turn(fake, "make it a bit shorter", IntentReader(fake))
    assert turn.status == "done" and turn.intent.shorter
    fake = FakeProvider([reply(length_direction="shorter", edit=True), Reply("Gut.")])
    turn = run_turn(fake, "mach es etwas kürzer", IntentReader(fake))  # invented
    assert turn.status == "done" and turn.intent.shorter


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
        # read by the regexes, the fallback without a reading
        ("make it longer by 30 s", 30),
        ("make it shorter by 30 s", -30),
        ("make it 30 seconds more", 30),
        ("make it 30 s longer", 30),
        # a clip's or each clip's change, or a negated one: none
        ("make each clip 5 s longer", None),
        ("make m3 5 s longer", None),
        ("add 3 s before the crash", None),
        ("don't make it 30 s longer", None),
    ],
)
def test_the_regexes_change_is_the_fallback(text: str, change: float | None) -> None:
    merged = intent.merge(Intent.from_regex(text), None)
    assert merged.length_change == change and merged.target_seconds is None


@pytest.mark.parametrize("text", ["make each clip 5 s longer", "stretch it by 30 s"])
def test_the_models_change_stands_where_the_regexes_set_it_aside(text: str) -> None:
    """The model reads a clip's change as no change itself; with a reading its change stands
    where the English rules set a length aside (#1787)."""
    assert Intent.from_regex(text).length_change is None
    assert (
        intent.merge(Intent.from_regex(text), Intent(edit=True, length_change=30)).length_change
        == 30
    )
    assert intent.merge(Intent.from_regex(text), Intent(edit=True)).length_change is None


def test_a_change_left_out_is_none_beside_a_number_the_reply_gave() -> None:
    """#1749: a reply with a number gives its numbers whole, so a change it left out is none and
    its length stands (before, the regexes' 30 s change took the length's place). A reply with
    no number that left the change out keeps the regexes' change."""
    regex = Intent.from_regex("make it 30 s longer")
    model = parse(without("change_seconds", target_seconds=279.5, edit=True))
    assert model is not None and "change_seconds" not in model.unread
    merged = intent.merge(regex, model)
    assert merged.target_seconds == 279.5 and merged.length_change is None
    model = parse(without("change_seconds", edit=True))
    assert model is not None and "change_seconds" in model.unread
    merged = intent.merge(regex, model)
    assert merged.target_seconds is None and merged.length_change == 30


def test_a_number_left_out_beside_a_number_given_is_none() -> None:
    """#1749 on a provider that drops nulls: only the clip length given, the target left out."""
    text = "the video is 2 minutes long, make the first clip 30 s"
    reply = {"v": INTENT_VERSION, "clip_seconds": 30, "edit": True}
    model = parse(reply)
    assert model is not None
    assert {"target_seconds", "range_action", "range_from"}.isdisjoint(model.unread)
    assert {"pauses", "length_bound", "remove"} <= set(model.unread)  # choices and flags stay
    got = intent.merge(Intent.from_regex(text), model)
    assert (got.target_seconds, got.clip_seconds) == (None, 30)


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
    fake = FakeProvider([reply(change_seconds=30, edit=True), Reply("Gut."), Reply("Gut.")])
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.intent.target_seconds == 54.0
    chat = fake.requests[1]["messages"]
    assert any("The user asked for about 54 s." in str(m["content"]) for m in chat)


# -- the roles of schema 5 in a turn (#1787); every message invented --------------------------


def at_positions(op: str, *positions: int, **fields: Any) -> Any:
    """A proposal of one ``op`` per clip at ``positions``, by the short ids the model is shown."""

    def answer_with(messages: list[dict[str, Any]]) -> Any:
        text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
        ids = [re.search(rf'"pos":\s*{n},\s*"id":\s*"(m\d+)"', text)[1] for n in positions]  # type: ignore[index]
        ops = [{"op": op, "id": sid, **fields} for sid in ids]
        return call("propose_edit", summary="Done", ops=ops)

    return answer_with


def system_rules(fake: FakeProvider) -> str:
    return fake.requests[1]["messages"][0]["content"]


def test_a_cut_off_the_end_in_another_language_gets_shorten_from_the_end() -> None:
    text = "schneide hinten 6 Sekunden weg"
    assert Intent.from_regex(text).cut_seconds is None  # the regexes read none
    reading = reply(change_seconds=-6, change_from="end", edit=True)
    fake = FakeProvider([reading, at_positions("trim", 1, 3, end_delta=-3)])
    turn = run_turn(fake, text, IntentReader(fake))
    assert (turn.intent.cut_seconds, turn.intent.cut_from) == (6.0, "end")
    assert turn.intent.target_seconds is None  # a cut, not a length to fit (#1787)
    assert system_rules(fake).endswith(
        'The user asks to cut 6 s off the end: use {"op": "shorten", "seconds": 6, '
        '"from": "end"}, not trim or remove; code picks the edges.'
    )
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal", turn.view()["events"]
    (own,) = event["suggestions"]
    assert own["ops"] == [{"op": "shorten", "seconds": 6.0, "from": "end"}]


def test_a_range_to_cut_in_another_language_names_cut_range() -> None:
    text = "supprime de 0:03 à 0:08"
    reading = reply(range_action="cut", range_from=3, range_to=8, edit=True, remove=True)
    fake = FakeProvider([reading, Reply("Ok."), Reply("Ok.")])
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.intent.cut_range == (3.0, 8.0) and not turn.intent.remove
    assert system_rules(fake).endswith(
        'The user asks to cut 3 s to 8 s of the video: use {"op": "cut_range", "edit_from": 3, '
        '"edit_to": 8}, not trim or remove.'
    )


@pytest.mark.parametrize(
    ("text", "span"),
    [
        # one time read as a range: the reader's slip, which its prompt now names; code keeps it
        ("lösche den Clip bei 1:30", (90, 120)),
        # an end in words, a range to the end, after or from one time: the user's range
        ("cut from 1:00 for thirty seconds", (60, 90)),
        ("schneide ab 1:00 dreißig Sekunden raus", (60, 90)),
        ("lösche alles nach 1:30", (90, 600)),
        ("delete everything after 1:30", (90, 600)),
        ("cut the dead air at 1:30", (90, 95)),
        ("cut the first thirty seconds", (0, 30)),
        # the end given
        ("cut 1:00 to 1:30", (60, 90)),
        ("schneide 1:30 bis 2:00 raus", (90, 120)),
        ("cut 30 seconds from 1:00", (60, 90)),
    ],
)
def test_a_cut_range_the_model_read_is_kept_as_read(text: str, span: tuple[float, float]) -> None:
    """Code turned a range from one time into the removal of the clip there (#1462), also a
    range the user gave in words ("schneide ab 1:00 dreißig Sekunden raus" removed a whole
    clip): only the model tells the two apart, so its range stands and removes no clip."""
    lo, hi = span
    fake = FakeProvider([reply(range_action="cut", range_from=lo, range_to=hi, edit=True)])
    got = IntentReader(fake).read(text)
    assert got is not None and got.cut_range == (float(lo), float(hi)) and not got.remove
    assert not intent.merge(Intent.from_regex(text), got).remove


def test_the_prompt_reads_a_clip_named_by_one_time_as_a_removal() -> None:
    """A clip at one time is a remove with no range (#1462: "lösche den Clip bei 1:30" was read
    as a cut of 1:30 to 2:00); the range rule names two times."""
    assert 'A clip named by one time ("the clip at 1:30") is remove, with no range.' in PROMPT
    assert "a part of the video named by two times" in PROMPT


def test_a_range_to_keep_in_another_language_is_the_keep_range() -> None:
    reading = reply(range_action="keep", range_from=2, range_to=12, edit=True)
    fake = FakeProvider([reading, Reply("Ok."), Reply("Ok.")])
    turn = run_turn(fake, "behalte nur 0:02 bis 0:12", IntentReader(fake))
    assert turn.intent.keep_range == (2.0, 12.0)


@pytest.mark.parametrize(
    ("low", "high", "rule", "state"),
    [
        (30, 40, '"seconds": 30}', "(6 s short)"),  # the sequence is 24 s
        (10, 20, '"seconds": 20}', "(4 s over)"),
        (20, 30, "", "(within)"),
    ],
)
def test_a_window_in_another_language_reaches_the_goal_line_and_fits_to_its_nearer_end(
    low: float, high: float, rule: str, state: str
) -> None:
    text = "fammi un video tra mezzo minuto e quaranta secondi"
    reading = reply(target_seconds=low, max_seconds=high, edit=True)
    fake = FakeProvider([reading, Reply("Ok."), Reply("Ok.")])
    turn = run_turn(fake, text, IntentReader(fake))
    assert (turn.intent.target_seconds, turn.intent.max_seconds) == (low, high)
    assert turn.intent.length_bound == "between"
    rules = system_rules(fake)
    chat = fake.requests[1]["messages"]
    goal = next(str(m["content"]) for m in chat if "The user asked for" in str(m["content"]))
    assert f"The user asked for {low} to {high} s. The sequence is 24 s now {state}" in goal
    if rule:
        assert f'The user asks for {low:g} to {high:g} s: use {{"op": "fit_to", {rule}' in rules
    else:
        assert "The user asks for" not in rules


def test_a_share_of_the_length_in_another_language_is_worked_out_by_code() -> None:
    text = "es dura demasiado, déjalo en la mitad"
    fake = FakeProvider([reply(change_factor=0.5, edit=True), Reply("Ok."), Reply("Ok.")])
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.intent.target_seconds == 12.0  # half of the 24 s planned
    assert 'use {"op": "fit_to", "seconds": 12}' in system_rules(fake)


def test_an_export_ask_in_another_language_is_not_sent_back() -> None:
    """The export flag read by the model in any language: a set_output it asks for goes
    through (#1787)."""
    text = "zet het rechtop met ondertiteling"
    assert not Intent.from_regex(text).output  # the regexes read none
    sets = call(
        "propose_edit",
        summary="Vertical with captions.",
        ops=[{"op": "set_output", "vertical": True, "captions": True}],
    )
    fake = FakeProvider([reply(output=True, edit=True), sets])
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.intent.output
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    assert turn.events[-1]["kind"] == "proposal"
    assert "The user asks to change the export" in system_rules(fake)


def test_a_clear_only_the_model_read_never_lets_its_proposal_remove_every_clip() -> None:
    """The owner's rule: a clear the model alone read opens no guard; code's own offer to
    clear is the user's to apply (#1787). The model's removals and nothing else are not sent
    back (it then proposed an unrelated sort, which ended the turn): code's clear is shown at
    once. A removal beside another op is sent back with the refusal."""
    text = "butta via tutto, si riparte"
    assert not Intent.from_regex(text).clear
    everything = at_positions("remove", 1, 2, 3)
    fake = FakeProvider([reply(clear=True, remove=True, edit=True), everything])
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.intent.clear_model and not turn.intent.clear
    assert len(fake.requests) == 2  # the reading and ONE request of the turn: no send-back
    assert not [e for e in turn.view()["events"] if e["kind"] == "rejected"]
    [offer] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert offer["after"] == [] and offer["summary"] == (
        "Remove all 3 clips to start over (the assistant didn't propose an edit)."
    )
    assert turn.status == "done"

    def removes_and_sorts(messages: list[dict[str, Any]]) -> Any:
        ops = [*everything(messages).tool_calls[0].arguments["ops"], {"op": "sort", "by": "score"}]
        return call("propose_edit", summary="Done", ops=ops)

    fake = FakeProvider(
        [reply(clear=True, remove=True, edit=True), removes_and_sorts, Reply("Ok.")]
    )
    turn = run_turn(fake, text, IntentReader(fake))
    back = str(fake.requests[2]["messages"][-1]["content"])
    assert "the app offers that clear for the user to confirm" in back
    assert "did not ask to clear" not in back  # it did, in the model's reading
    [offer] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert offer["after"] == [] and "start over" in offer["summary"]


def test_a_removal_of_every_clip_without_a_clear_in_the_reading_is_sent_back_as_before() -> None:
    fake = FakeProvider(
        [reply(remove=True, edit=True), at_positions("remove", 1, 2, 3), Reply("Ok.")]
    )
    turn = run_turn(fake, "butta via tutto", IntentReader(fake))
    back = str(fake.requests[2]["messages"][-1]["content"])
    assert "did not ask to clear or start over" in back
    assert not [e for e in turn.view()["events"] if e["kind"] == "proposal" and not e["after"]]


def test_a_clear_only_reading_gets_the_codes_clear_and_its_rebuild() -> None:
    """A clear the model read with no removal: code's own offer is not taken for a removal
    nobody asked for (#1787)."""
    text = "fang nochmal ganz von vorne an"
    assert not Intent.from_regex(text).clear
    p = project()
    p.target_total = 20.0
    fake = FakeProvider([reply(clear=True, edit=True), Reply("Gut."), Reply("Gut.")])
    turn = session.Turn(fake, p, text, reader=IntentReader(fake))
    turn.start()
    assert turn.done.wait(10)
    assert turn.intent.clear_model and not turn.intent.remove
    [offer] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert offer["after"] == [] and "start over" in offer["summary"]
    [rebuild] = offer["suggestions"]
    assert rebuild["after"]


def test_a_sequence_just_under_a_windows_shorter_end_is_inside_it() -> None:
    """fit_to stops within its tolerance of the length: a 24 s sequence is in 24.5 to 40 s, so
    no fit_to rule that fit_to would refuse as already there (#1787)."""
    reading = reply(target_seconds=24.5, max_seconds=40, edit=True)
    fake = FakeProvider([reading, Reply("Ok."), Reply("Ok.")])
    turn = run_turn(fake, "un video tra 24,5 e 40 secondi", IntentReader(fake))
    assert turn.intent.fit_seconds(24.0) is None
    assert "The user asks for" not in system_rules(fake)
    assert not [e for e in turn.view()["events"] if e["kind"] in ("rejected", "proposal")]


def test_an_english_clear_still_lets_the_models_proposal_remove_every_clip() -> None:
    fake = FakeProvider([at_positions("remove", 1, 2, 3)])
    turn = run_turn(fake, "start over", None)
    [prop] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert prop["after"] == []


def test_a_hosted_reply_missing_a_field_still_gives_the_others() -> None:
    """A provider without a schema that leaves a field out: the reading stands, the field
    left out is the regexes' (#1787)."""
    shape = {k: v for k, v in answer(target_seconds=90, edit=True).items() if k != "rename"}
    fake = FakeProvider(
        [Reply(json.dumps(shape)), Reply("Gut."), Reply("Gut.")], caps=Capabilities(True, False)
    )
    text = "rename the clips and mach daraus 90 Sekunden"
    turn = run_turn(fake, text, IntentReader(fake))
    assert turn.intent.target_seconds == 90.0 and turn.intent.renames
