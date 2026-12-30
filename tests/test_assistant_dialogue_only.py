"""A request to keep only the dialogue, or to start over with it, is built by code from the
dialogue marks (#2278): the marked rows stay in their order, the others go, no model call."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import A, B, FakeProvider, durations
from conftest import load_script, set_config
from cutpoint.assistant import dialogue_only, intent, intent_reader, providers, session
from cutpoint.assistant.providers import Reply

NOMINATED = {"signals": {"events": {"nominated": ["dialogue-story"]}}}
WIDENED = {"widened_from": {"start": 20.0, "end": 24.0, "label": "laughing"}}


def cand(cid: str, source: str, start: float, **mark: Any) -> dict[str, Any]:
    return {"id": cid, "source": source, "start": start, "end": start + 8, "score": 50, **mark}


CANDS = [
    cand("d1", A, 0.0, **NOMINATED),
    cand("w1", A, 20.0, **WIDENED),
    cand("l1", A, 40.0, label="laughter"),
    cand("l2", B, 5.0, label="laughing"),
    cand("d2", A, 60.0, **NOMINATED),  # marked, not in the sequence: never added
]


def row(cid: str, source: str = A, start: float = 0.0) -> dict[str, Any]:
    c = next((c for c in CANDS if c["id"] == cid), None)
    c = c or {"source": source, "start": start, "end": start + 8}
    label = f"{cid} clip"  # a real label: an empty one is filled in, a change of every row
    return {"id": cid, "source": c["source"], "start": c["start"], "end": c["end"], "label": label}


# a kept row with the fields a remove of others must not touch: its edges set by hand
EDGED = {**row("w1"), "start": 21.0, "exact": True, "sticky_start": True, "sticky_end": True}
SEQ = [row("l1"), row("d1"), row("l2"), EDGED, row("x9", A, 80.0)]  # x9: no moment

KEEP = {"edit": True, "dialogue": True, "subject_is": "talk", "clips": "kept"}
START_OVER = {"edit": True, "remove": True, "clear": True, "dialogue": True}
START_OVER |= {"subject_is": "talk", "clips": "new"}
TEXT = [Reply("Here is what I would do.", [], {}) for _ in range(8)]


class _Reader:
    """An intent reader that reads every message as the reply ``fields``."""

    def __init__(self, **fields: Any) -> None:
        self.fields = fields

    last: tuple[str, intent_reader.Reading] | None = None

    def read(self, text: str, cancelled: Any = None) -> intent.Intent | None:
        reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, **self.fields}
        reply = {k: v for k, v in reply.items() if v is not LEFT_OUT}
        found = intent_reader.parse(reply)
        reading = intent_reader.reading_of(reply)  # as IntentReader.read keeps it
        self.last = (text, reading) if found is not None else None
        return found


LEFT_OUT = object()  # a field's value in ``_Reader``'s fields: left out of the reply


def turn(
    fields: dict[str, Any],
    cands: list[Any] | None = None,
    seq: list[Any] | None = None,
    text: str = "x",
) -> tuple[session.Turn, FakeProvider]:
    """The turn of ``text`` read as ``fields`` (a clear the regexes read too: ``clear``, else
    ``clear_model``), whose model answers in text."""
    fake = FakeProvider(list(TEXT))
    cands = list(CANDS if cands is None else cands)
    proj = session.Project(cands, list(SEQ if seq is None else seq), durations(), "", "key0")
    t = session.Turn(fake, proj, text, reader=_Reader(**fields))
    t.start()
    assert t.done.wait(10)
    return t, fake


def proposals(t: session.Turn) -> list[dict[str, Any]]:
    return [e for e in t.view()["events"] if e["kind"] == "proposal"]


@pytest.mark.parametrize(
    ("fields", "text"), [(KEEP, "x"), (START_OVER, "start over")], ids=["keep", "start-over"]
)
def test_the_marked_rows_stay_in_order_and_the_others_go(fields: dict[str, Any], text: str) -> None:
    t, fake = turn(fields, text=text)
    assert t.status == "done" and fake.requests == []  # no model call to choose
    (p,) = proposals(t)
    assert [op["id"] for op in p["ops"]] == ["l1", "l2"]
    assert {op["op"] for op in p["ops"]} == {"remove"}
    # d2 is not added; x9, no analysed moment, stays in its place; the kept rows as they were
    assert p["after"] == [SEQ[1], SEQ[3], SEQ[4]]
    assert {c for r in p["diff"] for c in r["changes"]} == {"removed"}
    assert p["summary"] == (
        "Kept 2 dialogue clips, removed 2 other clips and left 1 clip that is not an analysed "
        "moment as it is. Only removals were made; ask next to reorder, trim or add clips."
    )
    assert p["suggestions"] == []
    reply = t.record()["reply"]  # the next turn's context holds the sentence too
    assert "Only removals were made; ask next to reorder, trim or add clips." in reply
    assert reply.endswith("(changes: 2 removed)")


def test_a_piece_of_a_marked_moment_stays_and_its_edges_are_kept() -> None:
    piece = {**row("d1"), "start": 2.0, "end": 5.0, "exact": True}
    t, _ = turn(KEEP, seq=[row("l1"), piece, row("l2")])
    (p,) = proposals(t)
    assert [(r["id"], r["start"], r["end"]) for r in p["after"]] == [("d1", 2.0, 5.0)]
    assert p["summary"] == (
        "Kept 1 dialogue clip and removed 2 other clips. "
        "Only removals were made; ask next to reorder, trim or add clips."
    )


@pytest.mark.parametrize("of", ["d1", "l1"], ids=["of-a-marked-moment", "of-an-unmarked-one"])
def test_a_piece_with_an_id_of_its_own_stays_in_place(of: str) -> None:
    """A piece a cut_range left has its own id: no moment is matched to it, marked or not."""
    piece = {**row(of), "id": "p1", "start": row(of)["start"] + 1}
    t, _ = turn(KEEP, seq=[row("l2"), piece, row("w1")])
    (p,) = proposals(t)
    assert [op["id"] for op in p["ops"]] == ["l2"]
    assert [r["id"] for r in p["after"]] == ["p1", "w1"]


@pytest.mark.parametrize(
    ("counts", "line"),
    [
        ((1, 1, 0), "Kept 1 dialogue clip and removed 1 other clip."),
        ((5, 9, 0), "Kept 5 dialogue clips and removed 9 other clips."),
        (
            (2, 1, 1),
            "Kept 2 dialogue clips, removed 1 other clip and left 1 clip that is not an "
            "analysed moment as it is.",
        ),
        (
            (1, 3, 2),
            "Kept 1 dialogue clip, removed 3 other clips and left 2 clips that are not "
            "analysed moments as they are.",
        ),
    ],
)
def test_the_summary_counts_each_kind_of_clip(counts: tuple[int, int, int], line: str) -> None:
    assert dialogue_only.kept_line(*counts) == line


def _plain(t: session.Turn) -> list[tuple[Any, ...]]:
    return [(e["kind"], e.get("text"), e.get("ops")) for e in t.view()["events"]]


def _main_like(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any], **kw: Any
) -> tuple[list[Any], list[Any]]:
    """The events and requests of the turn with code's offer, then as on main (no offer)."""
    t, fake = turn(fields, **kw)
    with monkeypatch.context() as m:
        m.setattr(dialogue_only, "offer", lambda _turn, _reader: False)
        t0, fake0 = turn(fields, **kw)
    assert _plain(t) == _plain(t0) and t.status == t0.status == "done"
    return fake.requests, fake0.requests


@pytest.mark.parametrize(
    "kw",
    [
        {"cands": [cand("l1", A, 40.0), cand("l2", B, 5.0)]},  # a project with no marks
        {"seq": [row("l1"), row("l2")]},  # the marked moments are not in the sequence
        {"cands": [], "seq": [row("l1"), row("x9", A, 80.0)]},  # no candidates
        {"seq": [row("d1"), row("w1")]},  # every row is dialogue: nothing to remove
        {"seq": [row("x9", A, 80.0), row("x8", B, 0.0)]},  # no row is an analysed moment
        {"seq": [row("d1"), row("x9", A, 80.0)]},  # dialogue and unknown rows: nothing to remove
    ],
    ids=[
        "no-marks",
        "none-in-sequence",
        "no-candidates",
        "all-dialogue",
        "only-unknown-rows",
        "dialogue-and-unknown-rows",
    ],
)
def test_without_marked_rows_to_keep_the_model_s_turn_is_sent_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch, kw: dict[str, Any]
) -> None:
    got, main = _main_like(monkeypatch, KEEP, **kw)
    assert got and json.dumps(got, sort_keys=True) == json.dumps(main, sort_keys=True)


@pytest.mark.parametrize(
    "fields",
    [
        {"edit": True, "dialogue": True, "subject_is": "talk", "clips": "new"},  # no keep/clear
        KEEP | {"target_seconds": 60.0},  # a length too: the model's turn
        KEEP | {"output": True},
        {"edit": True, "clips": "kept"},  # keeps, not about dialogue
        START_OVER,  # of "x": a clear only the model read (clear_model)
    ],
    ids=["dialogue-alone", "with-length", "with-export", "not-dialogue", "clear-model-only"],
)
def test_a_reading_that_asks_more_or_other_is_left_to_the_model(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any]
) -> None:
    got, main = _main_like(monkeypatch, fields)
    assert got and json.dumps(got, sort_keys=True) == json.dumps(main, sort_keys=True)


TOPIC = {"subject_is": "topic"}
ASKS_MORE = [  # each message with its reading as the reader's prompt gives it (review of #2282)
    ("Keep the dialogue but remove clip 3", KEEP | {"remove": True}),
    ("Keep only the dialogue about the kitchen", KEEP | TOPIC | {"subject": "the kitchen"}),
    (
        "Start over with only the conversation about the trip",
        START_OVER | TOPIC | {"subject": "the trip"},
    ),
    ("Keep only the dialogue and m7", KEEP),
    ("Keep only the funny dialogue", KEEP | {"subject_is": "quality", "subject": "funny"}),
    ("Start over, only the dialogue, and make it 60 seconds", START_OVER | {"target_seconds": 60}),
    ("Keep only the dialogue and make it vertical", KEEP | {"output": True}),
]


@pytest.mark.parametrize(("text", "fields"), ASKS_MORE, ids=[t for t, _f in ASKS_MORE])
def test_a_message_that_asks_more_than_the_dialogue_is_left_to_the_model(
    monkeypatch: pytest.MonkeyPatch, text: str, fields: dict[str, Any]
) -> None:
    got, main = _main_like(monkeypatch, fields, text=text)
    assert got and json.dumps(got, sort_keys=True) == json.dumps(main, sort_keys=True)


STILL_BUILT = [  # a part, a moment or an order no reading field and no helper of intent.py names
    ("Keep only the dialogue from the second half", KEEP),
    ("Keep only the dialogue and the intro", KEEP | {"subject": "the dialogue and the intro"}),
    ("Keep only the dialogue but move the last one first", KEEP),
]


@pytest.mark.parametrize(("text", "fields"), STILL_BUILT, ids=[t for t, _f in STILL_BUILT])
def test_what_no_reading_tells_apart_is_still_built_from_the_marks(
    text: str, fields: dict[str, Any]
) -> None:
    """A known limit (docs/known-limits.md): the rest of such a message is not done."""
    t, fake = turn(fields, text=text)
    assert fake.requests == [] and len(proposals(t)) == 1


@pytest.mark.parametrize(("text", "fields"), STILL_BUILT, ids=[t for t, _f in STILL_BUILT])
def test_what_the_reader_calls_more_than_its_fields_is_left_to_the_model(
    monkeypatch: pytest.MonkeyPatch, text: str, fields: dict[str, Any]
) -> None:
    """The same readings with ``other`` true: sent as with no code proposal (#2278)."""
    got, main = _main_like(monkeypatch, fields | {"other": True}, text=text)
    assert got and json.dumps(got, sort_keys=True) == json.dumps(main, sort_keys=True)


ASKS_BESIDE = [  # the shapes of the request beside the dialogue, read with other true (#2278)
    (
        "keep the dialogue bits only, the newest first",
        KEEP | {"subject": "the dialogue bits", "other": True},
    ),
    (
        "cooking banter and dialogue only, plus the clip at the end",
        KEEP | {"subject": "cooking banter and dialogue", "other": True},
    ),
    ("keep the talking and only its first half", KEEP | {"other": True}),
]


@pytest.mark.parametrize(("text", "fields"), ASKS_BESIDE, ids=[t for t, _f in ASKS_BESIDE])
def test_an_order_a_part_or_another_clip_beside_the_dialogue_is_the_model_s(
    monkeypatch: pytest.MonkeyPatch, text: str, fields: dict[str, Any]
) -> None:
    got, main = _main_like(monkeypatch, fields, text=text)
    assert got and json.dumps(got, sort_keys=True) == json.dumps(main, sort_keys=True)


@pytest.mark.parametrize(("other", "built"), [(False, True), (True, False), (LEFT_OUT, False)])
def test_only_a_reading_of_nothing_else_is_built_by_code(other: Any, built: bool) -> None:
    """``other`` false: code's proposal, no chat request; true or left out: the model's turn."""
    t, fake = turn(KEEP | {"other": other}, text="leave only the parts where people chat")
    assert (fake.requests == []) is built
    said = [p["summary"].endswith(dialogue_only.ONLY_REMOVALS) for p in proposals(t)]
    assert any(said) is built


def test_a_clip_named_by_number_is_the_model_s_beside_nothing_else_read() -> None:
    t, fake = turn(KEEP | {"other": False}, text="keep only the dialogue and m4")
    assert fake.requests and t.status == "done"


@pytest.mark.parametrize(
    ("text", "fields"),
    [("only keep the dialogue bits", KEEP), ("start over with only the dialogue bits", START_OVER)],
    ids=["keep", "start-over"],
)
def test_the_bench_messages_are_built_from_the_marks(text: str, fields: dict[str, Any]) -> None:
    t, fake = turn(fields, text=text)
    assert fake.requests == [] and [op["id"] for op in proposals(t)[0]["ops"]] == ["l1", "l2"]


@pytest.mark.parametrize("why", ["no-reader", "other-text", "reader-failed"])
def test_without_the_reading_of_this_text_the_model_s_turn_goes_on(why: str) -> None:
    fake = FakeProvider(list(TEXT))
    proj = session.Project(list(CANDS), list(SEQ), durations(), "", "key0")
    reader = _Reader(**START_OVER)
    if why == "other-text":
        reader.read = lambda text, cancelled=None: _Reader(**START_OVER).read("another")
    if why == "reader-failed":
        reader.read = lambda text, cancelled=None: None
    text = "start over with only the dialogue"  # the regexes read dialogue and clear
    t = session.Turn(fake, proj, text, reader=None if why == "no-reader" else reader)
    if why == "other-text":  # the reading is of another message: its subject is not this one's
        subject = intent_reader.Subject(None, "talk", "new")
        reader.last = ("another", intent_reader.Reading(subject, {}, False))
    t.start()
    assert t.done.wait(10)
    assert t.intent.dialogue and t.intent.clear
    # the model is asked; at the end, code's clear of today (every clip), not the marks' keep
    assert fake.requests and all(p["summary"].startswith("Remove all") for p in proposals(t))


def test_removals_that_do_not_apply_leave_the_model_s_turn_as_on_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def none(self: Any, mapped: Any, clears: bool = False) -> tuple[None, str]:
        return None, "these ops do not apply"

    with monkeypatch.context() as m:
        m.setattr(session.Turn, "_checked_real", none)
        got, main = _main_like(monkeypatch, KEEP)
    assert got and json.dumps(got, sort_keys=True) == json.dumps(main, sort_keys=True)


ODD_MARKS = [
    {"signals": None},
    {"signals": "dialogue-story"},
    {"signals": {"events": "dialogue-story"}},
    {"signals": {"events": {"nominated": "dialogue-story"}}},
    {"signals": {"events": {"nominated": [None, 3, True]}}},
    {"widened_from": True},
    {"widened_from": "yes"},
    {"widened_from": None},
    {"widened_from": {}},
    {"widened_from": ["start", 1]},
]


@pytest.mark.parametrize("mark", ODD_MARKS, ids=[json.dumps(m) for m in ODD_MARKS])
def test_an_odd_mark_marks_nothing_and_raises_nothing(
    monkeypatch: pytest.MonkeyPatch, mark: dict[str, Any]
) -> None:
    assert dialogue_only.marked({"id": "o1", **mark}) is False
    odd = [cand("o1", A, 0.0, **mark), cand("l1", A, 40.0)]
    got, main = _main_like(monkeypatch, KEEP, cands=odd, seq=[row("o1", A, 0.0), row("l1")])
    assert json.dumps(got, sort_keys=True) == json.dumps(main, sort_keys=True)


@pytest.mark.parametrize("value", [None, "x", 3, [], {}, ("dialogue-story",)])
def test_marked_takes_any_value(value: Any) -> None:
    assert dialogue_only.marked(value) is False


def test_an_empty_sequence_is_left_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    got, main = _main_like(monkeypatch, KEEP, seq=[])
    assert json.dumps(got, sort_keys=True) == json.dumps(main, sort_keys=True)


# -- the two bench cases, through the bench's own path with a scripted model -----------------------
ce = load_script("chat_eval")
CASES = {c["id"]: c for c in ce.load_cases()}
BENCH = {  # each case's reading on main with the local model (fields of the reader's reply)
    "mx-keep-dialogue-only": KEEP,
    "cl-start-over-dialogue": START_OVER,
}


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from cutpoint.state import reset_state  # noqa: PLC0415

    w = tmp_path / "work"
    monkeypatch.setenv("CUTPOINT_PROJECTS_DIR", str(w / "projects"))
    monkeypatch.setenv("CUTPOINT_CACHE_DIR", str(w / "cache"))
    reset_state()
    return w


@pytest.mark.script
@pytest.mark.parametrize("cid", list(BENCH))
def test_the_bench_case_passes_its_checks_offline(
    cid: str, work: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read = json.dumps({"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, **BENCH[cid]})

    def step(messages: list[dict[str, Any]]) -> Reply:
        if messages[0]["content"].startswith(intent_reader.PROMPT):
            return Reply(read, [], {})
        return Reply("Here is what I would do.", [], {})

    fake = FakeProvider([step] * 8)
    fake.local = False
    set_config(home, assistant={"consent": [providers.consent_key(fake)]})
    monkeypatch.setattr(intent_reader, "reader_for", intent_reader.IntentReader)
    runner = ce.Runner(fake, ce.Budget(), work)
    run = ce.run_all(runner, [CASES[cid]])["cases"][cid]["runs"][0]
    assert {k: v for k, v in run["checks"].items() if v is not None} == {}
    assert run["requests"] == 1  # the reader's alone
