"""AI Chat building to a length target with clean clip ends (#738): the lengths and the target the
model sees, a short or mislabelled proposal sent back once, lengthened/shortened diffs, the
exported edges (planner and route) and the snapping of a lengthened end to the end of a phrase.

The model is the scripted ``FakeProvider`` of ``test_assistant``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from assistant_helpers import (
    CANDS,
    CLAIMS,
    SEQ,
    A,
    B,
    FakeProvider,
    Reply,
    _Resp,
    call,
    durations,
    project,
    run,
)
from cutpoint import cache
from cutpoint.assistant import (
    context,
    edges,
    intent,
    intent_reader,
    ops,
    proposing,
    providers,
    session,
    topup,
)
from cutpoint.clips import EXACT_KEYS
from test_assistant_routes import proj as proj


class Planner:
    """Stands in for :class:`edges.EdgePlanner`: every end is ``extra`` seconds later, and a
    phrase ends 3 s after where it is asked."""

    def __init__(self, extra: float = 0.0) -> None:
        self.extra = extra
        self.asked: list[list[str]] = []

    def plan(self, rows, **_kw):
        self.asked.append([r["id"] for r in rows])
        return {r["id"]: (r["start"], r["end"] + self.extra) for r in rows}

    def phrase_end(self, _source: str, t: float) -> float:
        return t + 3.0


def planned_project(extra: float = 0.0, **kw: Any) -> session.Project:
    p = project(**kw)
    p.edges = Planner(extra)  # type: ignore[assignment]
    return p


def propose(summary: str, *ops_: dict[str, Any]) -> Any:
    return call("propose_edit", summary=summary, ops=list(ops_))


def kinds(turn: session.Turn) -> list[str]:
    return [e["kind"] for e in turn.view()["events"]]


# -- what the model sees: lengths as exported, room, the total, the target, the score scale -----


def test_the_sequence_shows_each_clip_as_exported_with_its_room_and_a_total() -> None:
    table = context.MomentTable(list(CANDS), list(SEQ))
    table.durations = durations()
    table.planned = {"c2": (40.0, 53.5)}  # the export finishes the sentence 3.5 s later
    rows = [json.loads(x) for x in context.sequence_block(table).splitlines()[1:-1]]
    assert rows[0] | {"label": ""} == {
        "pos": 1,
        "id": "m2",
        "file": "a.mp4",
        "start": 40.0,
        "end": 50.0,
        "len": 13.5,
        "room_before": 10.0,  # capped (a trim moves an edge out by 10 s at most)
        "room_after": 10.0,
        "label": "",
    }
    assert rows[1]["len"] == 4.0 and rows[1]["room_after"] == 10.0  # raw where nothing is planned
    assert rows[-1] == {"total": {"clips": 3, "len": 27.5}}
    assert table.row("c2")["len"] == 13.5 and table.row("c1")["len"] == 10.0  # a moment not in it


def test_the_target_is_in_the_context() -> None:
    table = context.MomentTable(list(CANDS), list(SEQ))
    msgs = context.build_messages(table, [], "make it 4 min", context.budget(8192), target=240)
    assert "asked for about 240 s. The sequence is 24 s now (216 s short)" in msgs[1]["content"]


def test_scores_are_0_100_except_the_visual_pool_which_is_0_10() -> None:
    plain = context.MomentTable(list(CANDS), [])
    both = context.MomentTable([*CANDS, {**CANDS[0], "id": "v1", "pool": "visual"}], [])
    first = context.build_messages(plain, [], "hi", context.budget(8192))[1]["content"]
    second = context.build_messages(both, [], "hi", context.budget(8192))[1]["content"]
    assert "(score 0-100;" in first
    assert "score 0-100, but 0-10 for the visual pool" in second


# -- the planner's lengths reach the model --------------------------------------------------------


def test_a_turn_gives_the_model_the_exported_lengths() -> None:
    fake = FakeProvider(
        [call("find_moments", query="jump"), propose("Add", {"op": "add", "id": "m1"})]
    )
    turn = run(fake, "add the laugh", proj=planned_project(extra=2.0))
    assert turn.status == "done"
    context_message = fake.requests[0]["messages"][1]["content"]
    assert '"len":12.0' in context_message.replace(" ", "")  # c2: 10 s raw, 12 s exported
    assert '"total":{"clips":3,"len":30.0}' in context_message.replace(" ", "")


# -- a proposal that falls short of the asked length is sent back once -----------------------------


def test_a_proposal_short_of_the_asked_length_is_sent_back_three_times_then_taken() -> None:
    add = {"op": "add", "id": "m1"}
    fake = FakeProvider([propose("Add the laugh", add)] * 4)
    turn = run(fake, "build about 4 minutes")
    assert turn.status == "done", turn.error
    sent_back = fake.requests[1]["messages"][-1]["content"]
    assert "makes 34 s of the 240 s asked; add about 206 s more" in sent_back
    assert kinds(turn) == ["rejected"] * 3 + ["proposal"]  # the fourth is accepted as it is
    assert "34 s of the 240 s" in turn.view()["events"][0]["text"]
    assert turn.view()["events"][3]["length"] > 34.0  # topped up by code
    assert turn.view()["events"][3]["auto"]["lengthened"]


def test_a_proposal_that_reaches_the_length_or_a_message_without_one_is_not_sent_back() -> None:
    long_add = {"op": "add", "id": "m1", "start": 0, "end": 30}
    fake = FakeProvider([propose("Add the laugh", long_add)])
    turn = run(fake, "build about 50 s")  # 24 + 30 = 54 s
    assert kinds(turn) == ["proposal"]
    fake = FakeProvider([propose("Add the laugh", {"op": "add", "id": "m1"})])
    assert kinds(run(fake, "add the laugh")) == ["proposal"]


def test_the_length_checked_is_the_exported_one() -> None:
    add = {"op": "add", "id": "m1", "start": 0, "end": 30}  # 54 s raw
    fake = FakeProvider([propose("Add the laugh", add)])
    # four clips end 20 s later when exported (4 x 20 = 80 s more): 134 s
    turn = run(fake, "make it 130 s", proj=planned_project(extra=20.0))
    assert kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["length"] == 134.0
    turn = run(
        FakeProvider([propose("Add the laugh", add)] * 4),
        "make it 200 s",
        proj=planned_project(20.0),
    )
    assert kinds(turn) == ["rejected"] * 3 + ["proposal"]


# -- a summary that claims what the ops do not do is sent back once --------------------------------


def test_a_summary_that_claims_a_change_the_ops_do_not_make_is_replaced_by_a_true_one() -> None:
    add = {"op": "add", "id": "m1"}
    fake = FakeProvider([propose("Extended the jump and added the laugh", add)])
    turn = run(fake, "add the laugh")
    assert turn.status == "done", turn.error
    assert kinds(turn) == ["proposal"]  # a summary alone does not lose the proposal
    assert turn.view()["events"][0]["summary"] == "Changes: 1 added; 34 s in all."
    # inside the asked length the same (24 + 10 = 34 s of 30)
    turn = run(FakeProvider([propose("Extended the jump", add)]), "make it 30 s")
    assert kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["summary"].startswith("Changes:")
    # outside it, the length is what sends it back, and the summary is told with it once
    fake = FakeProvider([propose("Extended the jump", add)] * 2)
    run(fake, "make it 90 s")
    sent_back = fake.requests[1]["messages"][-1]["content"]
    assert "summary says it extended" in sent_back and "really make: 1 added" in sent_back


def test_a_summary_that_matches_its_ops_goes_through() -> None:
    lengthen = {"op": "trim", "id": "m2", "end_delta": 5}
    fake = FakeProvider([propose("Lengthened the jump by 5 s", lengthen)])
    assert kinds(run(fake, "longer jump")) == ["proposal"]
    shift = [{"op": "trim", "id": "m2", "end_delta": 5}, {"op": "move", "id": "m3", "to": 1}]
    fake = FakeProvider([propose("Trimmed the jump and moved the crash first", *shift)])
    assert kinds(run(fake, "tidy")) == ["proposal"]


@pytest.mark.parametrize(
    ("summary", "op", "claimed"),
    [
        ("Shortened the jump", {"op": "trim", "id": "m2", "end_delta": 5}, "shortened"),
        ("Removed the crash", {"op": "add", "id": "m1"}, "removed"),
        ("Moved the laugh first", {"op": "add", "id": "m1"}, "moved"),
        ("Graded the colors", {"op": "add", "id": "m1"}, "color"),
    ],
)
def test_each_claim_is_checked_against_the_diff(summary: str, op: dict, claimed: str) -> None:
    rows = ops.apply_ops(
        SEQ, [{**op, "id": "c1" if op["id"] == "m1" else "c2"}], CANDS, durations()
    )
    gap = ops.summary_gap(summary, rows.diff, rows.color)
    assert gap is not None and claimed in gap


def test_a_later_turn_sees_what_the_proposal_really_changed() -> None:
    fake = FakeProvider(
        [propose("Lengthened the jump", {"op": "trim", "id": "m2", "end_delta": 5})]
    )
    rec = run(fake, "longer").record()
    assert rec["reply"] == "Proposed: Lengthened the jump (changes: 1 lengthened)"


# -- the diff tells lengthened from shortened -------------------------------------------------------


def test_the_diff_tells_lengthened_shortened_and_shifted_clips_apart() -> None:
    cases = {
        "lengthened": {"op": "trim", "id": "c2", "end_delta": 2},
        "shortened": {"op": "trim", "id": "c2", "start_delta": 2},
        "trimmed": {"op": "trim", "id": "c2", "start_delta": 2, "end_delta": 2},
    }
    for want, op in cases.items():
        out = ops.apply_ops(SEQ, [op], CANDS, durations())
        assert [r["changes"] for r in out.diff if r["changes"]] == [[want]], want
    assert ops.change_counts([{"changes": ["added"]}, {"changes": ["lengthened"]}], None) == (
        "1 added, 1 lengthened"
    )


# -- guardrails ---------------------------------------------------------------------------------


def test_ops_sent_as_a_json_string_are_taken() -> None:
    text = json.dumps([{"op": "add", "id": "m1"}])
    turn = run(FakeProvider([call("propose_edit", summary="Add the laugh", ops=text)]), "add it")
    assert kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["ops"] == [{"op": "add", "id": "c1"}]


def test_a_proposal_that_removes_every_clip_needs_the_user_to_ask_for_it() -> None:
    wipe = [
        {"op": "remove", "id": "m2"},
        {"op": "remove", "id": "m3"},
        {"op": "remove", "id": "m4"},
    ]
    fake = FakeProvider([propose("Remove them all", *wipe), propose("Remove them all", *wipe)])
    turn = run(fake, "make the montage better")
    assert turn.status == "failed" or kinds(turn)[:1] == ["rejected"]
    assert "remove every clip" in fake.requests[1]["messages"][-1]["content"]
    assert "proposal" not in kinds(turn)
    fake = FakeProvider([propose("Remove them all", *wipe)])
    assert kinds(run(fake, "start over")) == ["proposal"]
    fake = FakeProvider([propose("Remove them all", *wipe)])
    assert kinds(run(fake, "clear the sequence")) == ["proposal"]


def test_a_rejected_attempt_is_an_event_saved_with_the_turn(caplog) -> None:
    bad = propose("x", {"op": "trim", "id": "m2", "end": 999})
    fake = FakeProvider([bad, propose("Add the laugh", {"op": "add", "id": "m1"})])
    with caplog.at_level("INFO", logger="cutpoint.assistant.proposing"):
        turn = run(fake, "add the laugh")
    assert kinds(turn) == ["rejected", "proposal"]
    event = turn.record()["events"][0]
    assert event["kind"] == "rejected" and "is past the source's" in event["text"]
    assert any("proposal not accepted" in r.message for r in caplog.records)


# -- Ollama: AI Chat's sampling, not the Vision role's ---------------------------------------------


def test_the_vision_role_keeps_the_models_own_sampling() -> None:
    chat = providers.OllamaProvider("http://h:1", "m", 8192)
    assert chat.options() == {
        "num_ctx": 8192,
        "temperature": providers.CHAT_TEMPERATURE,
        "presence_penalty": 1.5,
        "top_k": 20,
        "top_p": 0.95,
        "num_predict": 16384,
    }
    seen = providers.make_vision(providers.AssistantSettings("ollama", "m", "http://h:1", 8192))
    assert isinstance(seen, providers.OllamaProvider) and seen.options() == {"num_ctx": 8192}


# -- snapping a lengthened end to the end of the phrase ---------------------------------------------


def test_a_trim_that_lengthens_an_end_ends_at_the_phrase_end_never_past_the_source() -> None:
    def snap(_source: str, t: float) -> float:
        return t + 3.0

    def end_of(op: dict[str, Any], **kw: Any) -> float:
        out = ops.apply_ops(SEQ, [{"op": "trim", "id": "c2", **op}], CANDS, durations(), **kw)
        assert out.error is None, out.error
        return out.after[0]["end"]

    assert end_of({"end_delta": 2}, snap=snap) == 55.0  # 52 -> 55
    assert end_of({"end": 56}, snap=snap) == 59.0
    assert end_of({"end": 60}, snap=snap) == 60.0  # the snap stays within +10 s of 50
    assert end_of({"end_delta": 2}) == 52.0  # no hook: where asked
    assert end_of({"end_delta": -2}, snap=snap) == 48.0  # shorter ends stay
    assert end_of({"start_delta": -2}, snap=snap) == 50.0  # a start is not snapped
    assert end_of({"end_delta": 2}, snap=lambda _s, t: t + 50) == 60.0  # at most +10 s from 50
    late = [{"id": "c2", "source": A, "start": 40.0, "end": 95.0, "label": "jump"}]
    out = ops.apply_ops(
        late,
        [{"op": "trim", "id": "c2", "end_delta": 2}],
        CANDS,
        durations(),
        snap=lambda _s, t: t + 50,
    )
    assert out.after[0]["end"] == 100.0  # the source ends at 100 s


def test_a_turns_lengthening_trim_is_snapped_to_the_phrase() -> None:
    lengthen = propose("Lengthened the jump", {"op": "trim", "id": "m2", "end_delta": 2})
    turn = run(FakeProvider([lengthen]), "longer jump", proj=planned_project())
    assert turn.view()["events"][0]["after"][0]["end"] == 55.0


def words(*spans: tuple[float, float]) -> list[dict[str, Any]]:
    return [{"word": "w", "start": a, "end": b} for a, b in spans]


@pytest.fixture
def planner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> edges.EdgePlanner:
    # speech 10-12.5 (words 0.3 s apart run on), a pause, speech 20-21
    spoken = words((10, 10.5), (10.8, 11.5), (11.8, 12.5), (20, 21))
    monkeypatch.setattr(edges.sources, "source_words", lambda _src, _lang=None: spoken)
    monkeypatch.setattr(edges.sources, "parts", lambda _p: [])  # no cached transcript file
    return edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)


def test_the_phrase_end_is_the_last_word_of_the_speech_that_runs_on_and_a_breath(planner) -> None:
    assert planner.phrase_end(A, 11.0) == pytest.approx(12.9)  # 12.5 + breath 0.4
    assert planner.phrase_end(A, 20.5) == pytest.approx(21.4)
    assert planner.phrase_end(A, 15.0) == 15.0  # silence: where it was asked
    assert planner.phrase_end(A, 5.0) == 5.0
    assert planner.phrase_end(A, 12.6) == 12.6  # after the phrase


def test_the_phrase_end_reads_the_transcript_of_the_projects_forced_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str | None] = []

    def source_words(_src: Path, language: str | None = None) -> list[dict[str, Any]]:
        asked.append(language)
        return words((10, 10.5), (10.8, 11.5))

    monkeypatch.setattr(edges.sources, "source_words", source_words)
    monkeypatch.setattr(edges.sources, "parts", lambda _p: [])
    plan = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    plan.phrase_end(A, 11.0)
    (tmp_path / "highlights.json").write_text(json.dumps({"settings": {"language": "de"}}))
    plan.phrase_end(A, 11.0)
    assert asked == [None, "de"]  # the chains of each language are kept apart


def test_a_new_transcript_drops_the_cached_phrase_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cdir = tmp_path / "cache"
    cdir.mkdir()
    transcript = cdir / "transcript-small.json"
    monkeypatch.setattr(
        edges.sources, "parts", lambda _p: [SimpleNamespace(offset=0.0, cdir=cdir, end=None)]
    )
    spoken = [words((10, 10.5), (10.8, 11.5))]
    reads = []

    def source_words(_src: Path, _lang: str | None = None) -> list[dict[str, Any]]:
        reads.append(1)
        return spoken[0]

    monkeypatch.setattr(edges.sources, "source_words", source_words)
    plan = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    transcript.write_text("[]")
    first = plan.phrase_end(A, 11.0)
    assert plan.phrase_end(A, 11.0) == first and len(reads) == 1  # cached
    spoken[0] = words((10, 10.5), (10.8, 13.0))  # the video was transcribed again
    transcript.write_text('["new"]')
    assert plan.phrase_end(A, 11.0) == pytest.approx(13.4)
    assert len(reads) == 2
    assert len(plan._chains) == 1 and len(plan._words) == 1  # the old transcript's are gone


def test_no_transcript_leaves_the_end_where_it_was_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edges.sources, "source_words", lambda _src, _lang=None: None)
    monkeypatch.setattr(edges.sources, "parts", lambda _p: [])
    assert edges.EdgePlanner(tmp_path).phrase_end(A, 11.0) == 11.0


# -- planning the exported edges ----------------------------------------------------------------------


class Plan:
    def __init__(self, entry: dict[str, Any], start: float, end: float) -> None:
        self.entry, self.start, self.end = entry, start, end


@pytest.fixture
def planning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``plan_edges`` and ``probe`` replaced: the calls are recorded, the ends move 1.5 s."""
    seen: dict[str, Any] = {"calls": []}

    def fake_plan(moments, project, **kw):
        seen["calls"].append({"moments": moments, "project": project, **kw})
        return [Plan(m, m["start"] - 0.5, m["end"] + 1.5) for m in moments]

    monkeypatch.setattr(edges, "plan_edges", fake_plan)
    monkeypatch.setattr(edges, "probe", lambda p: p)
    cache.save_json(
        tmp_path / "highlights.json", {"style": "funny", "settings": {"language": "en"}}
    )
    return seen


def test_a_clip_the_export_drops_is_zero_length_with_a_reason(
    tmp_path: Path, planning, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        edges, "plan_edges", lambda moments, project, **kw: [Plan(m, 0.0, 9.0) for m in moments[:1]]
    )
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    got, reasons = planner.explain(SEQ)
    dropped = SEQ[1]["id"]
    assert got[dropped][0] == got[dropped][1]
    assert reasons[dropped] == "inside another clip"


def test_the_planner_plans_with_smart_tails_and_speech_aware_cuts_on(
    tmp_path: Path, planning
) -> None:
    got = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name).plan(SEQ)
    assert got["c2"] == (39.5, 51.5) and set(got) == {"c2", "c3", "x9"}
    call_ = planning["calls"][0]
    assert call_["tail"].enabled and call_["speech"].enabled and call_["language"] == "en"
    assert all("smart_tail" not in m and "speech_aware" not in m for m in call_["moments"])


def test_a_flag_off_or_a_rows_own_off_reaches_the_plan(tmp_path: Path, planning) -> None:
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    planner.plan(SEQ, smart_tail=False)
    assert all(m["smart_tail"] is False for m in planning["calls"][-1]["moments"])
    rows = [{**SEQ[0], "speech_aware": False}, *SEQ[1:]]
    planner.plan(rows)
    flags = [m.get("speech_aware") for m in planning["calls"][-1]["moments"]]
    assert flags == [False, None, None]


def test_an_exact_row_is_planned_at_its_own_edges(tmp_path: Path, planning) -> None:
    """An add_range row reaches the plan with tails, speech pass and padding off, and the same
    rows with and without ``exact`` are two plans."""
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    planner.plan(SEQ)
    rows = [{**SEQ[0], "exact": True}, *SEQ[1:]]
    planner.plan(rows)
    assert len(planning["calls"]) == 2
    word, other, _ = planning["calls"][-1]["moments"]
    assert {k: word[k] for k in EXACT_KEYS} == EXACT_KEYS
    assert "smart_tail" not in other and "speech_aware" not in other


def test_the_planner_reads_a_sources_words_once(tmp_path: Path, monkeypatch) -> None:
    asked: list[Path] = []

    def source_words(src: Path, _language: str | None = None) -> list[dict[str, Any]]:
        asked.append(src)
        return words((10, 10.5), (11, 11.4))

    monkeypatch.setattr(edges.sources, "source_words", source_words)
    monkeypatch.setattr(edges.sources, "parts", lambda _p: [])
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    assert [w["start"] for w in planner.words(A)] == [10, 11]
    planner.phrase_end(A, 10.2)  # the phrase ends read the same words
    assert asked == [tmp_path / "a.mp4"]
    (tmp_path / "highlights.json").write_text(json.dumps({"settings": {"language": "de"}}))
    planner.words(A)  # another transcript: read again, and it replaces the one held
    assert len(asked) == 2 and len(planner._words) == 1
    monkeypatch.setattr(edges.sources, "source_words", lambda *_a: None)
    assert planner.words(B) == []  # no transcript: no words


def test_the_same_sequence_is_planned_once(tmp_path: Path, planning) -> None:
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    first = planner.plan(SEQ)
    assert planner.plan([dict(r) for r in SEQ]) == first
    assert len(planning["calls"]) == 1
    planner.plan([{**SEQ[0], "end": 51.0}, *SEQ[1:]])  # one trim: planned again
    assert len(planning["calls"]) == 2
    assert edges.length(SEQ, first) == pytest.approx(24 + 3 * 2.0)


def test_the_analysis_files_are_parsed_once_while_they_are_unchanged(
    tmp_path: Path, planning, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1085 A759: highlights.json and events.json are read and the events grouped once for
    many plans; a rewritten file, or other event types (a HUD preset changed), are read or
    grouped again, and a file held by hold_outputs is read from the hold."""
    ev = {"source": A, "kind": "audio", "label": "Laughter", "start": 41.0, "end": 42.0}
    cache.save_json(tmp_path / "events.json", {"events": [ev]})
    read: list[str] = []
    grouped: list[int] = []
    load_json, group_events = cache.load_json, edges.group_events
    mine = {"highlights.json", "events.json"}  # the presets are looked up each time (cheap)

    def counted(f: Path) -> Any:
        read.extend([f.name] if f.parent == tmp_path and f.name in mine else [])
        return load_json(f)

    monkeypatch.setattr(edges.cache, "load_json", counted)
    monkeypatch.setattr(edges, "group_events", lambda d, t: grouped.append(1) or group_events(d, t))
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)

    def events() -> dict[str, Any]:
        return planning["calls"][-1]["events"]

    planner.plan(SEQ)
    planner.plan([{**SEQ[0], "end": 51.0}, *SEQ[1:]])  # another sequence: planned again
    assert len(planning["calls"]) == 2
    assert sorted(read) == ["events.json", "highlights.json"] and len(grouped) == 1
    assert planning["calls"][0]["events"] is events()
    cache.save_json(tmp_path / "events.json", {"events": [{**ev, "start": 43.0}]})
    planner.plan([{**SEQ[0], "end": 52.0}, *SEQ[1:]])
    assert sorted(read) == ["events.json", "events.json", "highlights.json"]
    assert len(grouped) == 2 and [e["start"] for e in events()[str(Path(A))]] == [43.0]

    resolve = edges.eventtypes.resolve
    monkeypatch.setattr(edges.eventtypes, "resolve", lambda p, d: {A: ()})
    planner.plan([{**SEQ[0], "end": 53.0}, *SEQ[1:]])  # no event types now: grouped again
    assert len(read) == 3 and len(grouped) == 3
    monkeypatch.setattr(edges.eventtypes, "resolve", resolve)

    hl = {"style": "funny", "settings": {"language": "de"}}
    cache.save_json(tmp_path / "highlights.json", hl)
    planner.plan([{**SEQ[0], "end": 54.0}, *SEQ[1:]])
    assert read.count("highlights.json") == 2 and planning["calls"][-1]["language"] == "de"

    with cache.hold_outputs(tmp_path, ["events.json"]):  # analyze holds its results back
        cache.save_json(tmp_path / "events.json", {"events": [{**ev, "start": 47.0}]})
        planner.plan([{**SEQ[0], "end": 55.0}, *SEQ[1:]])
        assert [e["start"] for e in events()[str(Path(A))]] == [47.0]


def test_a_sequence_that_cannot_be_planned_keeps_its_raw_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planning
) -> None:
    def broken(*_a, **_k):
        raise ValueError("c2: 40.00-50.00 is outside a.mp4")

    monkeypatch.setattr(edges, "plan_edges", broken)
    got = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name).plan(SEQ)
    assert got == {r["id"]: (r["start"], r["end"]) for r in SEQ}


# -- the route the page asks for the planned edges ----------------------------------------------------


def test_the_edges_route_returns_each_rows_exported_range(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj, planning
) -> None:
    p, seq, _ids = proj
    before = {f: f.stat().st_mtime_ns for f in p.rglob("*") if f.is_file()}
    res = ui_client.post("/api/projects/cli/edges", json={"segments": seq})
    assert res.status_code == 200, res.text
    edges_ = res.json()["edges"]
    assert edges_[seq[0]["id"]] == {"start": seq[0]["start"] - 0.5, "end": seq[0]["end"] + 1.5}
    assert planning["calls"][0]["tail"].enabled and planning["calls"][0]["speech"].enabled
    off = ui_client.post(
        "/api/projects/cli/edges",
        json={"segments": seq, "smart_tail": False, "speech_aware": False},
    )
    assert off.status_code == 200
    assert all(m["smart_tail"] is False for m in planning["calls"][-1]["moments"])
    assert {
        f: f.stat().st_mtime_ns for f in p.rglob("*") if f.is_file()
    } == before  # writes nothing
    assert ui_client.post("/api/projects/cli/edges", json={"segments": "x"}).status_code == 400
    no_reason = ui_client.post("/api/projects/cli/edges", json={"segments": seq}).json()["edges"]
    assert all("reason" not in e for e in no_reason.values())  # fake plans carry no tail record
    bad = ui_client.post("/api/projects/cli/edges", json={"segments": seq, "smart_tail": "yes"})
    assert bad.status_code == 400
    assert ui_client.post(
        "/api/projects/cli/edges", json={}, headers={"X-Cutpoint-Token": "no"}
    ).status_code in (
        401,
        403,
    )


@pytest.fixture
def explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``plan_edges`` replaced by plans with tail, speech and padding records: c2 gets an event
    tail, c3 only a speech-aware move, x9 stays as it was."""
    seen: dict[str, Any] = {"calls": []}

    class Rich(Plan):
        def __init__(self, entry, start, end, *, tail=None, speech=None, pad_rec=None) -> None:
            super().__init__(entry, start, end)
            self.tail = SimpleNamespace(reason=tail[0], extension=tail[1]) if tail else None
            self.speech, self.pad_rec = speech, pad_rec

    def fake_plan(moments, project, **kw):
        seen["calls"].append({"moments": moments, **kw})
        by = {m["id"]: m for m in moments}
        out = []
        if "c2" not in by:  # the route test's own ids: the first row gets the event tail
            m = moments[0]
            out.append(Rich(m, m["start"], m["end"] + 10.22, tail=("event payoff (jump)", 10.22)))
        if "c2" in by:
            m = by["c2"]
            out.append(Rich(m, m["start"], m["end"] + 10.22, tail=("event payoff (jump)", 10.22)))
        if "c3" in by:
            m = by["c3"]
            out.append(Rich(m, m["start"] - 1, m["end"], speech={"start": {"moved": -1.0}}))
        if "x9" in by:
            m = by["x9"]
            out.append(Rich(m, m["start"], m["end"], tail=("min tail", 0.0)))
        return out

    monkeypatch.setattr(edges, "plan_edges", fake_plan)
    monkeypatch.setattr(edges, "probe", lambda p: p)
    cache.save_json(tmp_path / "highlights.json", {"style": "funny"})
    return seen


def test_a_moved_range_says_why_and_an_unmoved_one_does_not(tmp_path: Path, explained) -> None:
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    got, reasons = planner.explain(SEQ)
    assert reasons == {"c2": "event tail", "c3": "speech-aware"}
    assert got["c2"][1] == pytest.approx(SEQ[0]["end"] + 10.22)
    assert planner.explain(SEQ)[1] == reasons and len(explained["calls"]) == 1  # cached with it


def test_the_event_tail_smart_tail_and_extend_reasons() -> None:
    def plan(**kw: Any) -> Any:
        return SimpleNamespace(**{"tail": None, "speech": None, "pad_rec": None, **kw})

    assert edges._reason(plan(tail=SimpleNamespace(reason="audio settled", extension=2.0))) == (
        "smart tail"
    )
    assert edges._reason(plan(pad_rec={"applied": {"start": 0.0, "end": 1.5}})) == "extend"
    both = plan(
        tail=SimpleNamespace(reason="event payoff (x)", extension=3.0),
        pad_rec={"applied": {"start": 1.0, "end": 0.0}},
    )
    assert edges._reason(both) == "event tail, extend"
    assert edges._reason(plan()) is None


def test_the_other_export_settings_reach_the_plan(tmp_path: Path, explained) -> None:
    opts = edges.ExportOptions(
        event_window=4.0, tail_min=2.0, tail_max=6.0, speech_max_extend=3.0, extend_start=1.0
    )
    edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name).plan(SEQ, options=opts)
    call_ = explained["calls"][0]
    assert (call_["tail"].tail_min, call_["tail"].tail_max) == (2.0, 6.0)
    assert call_["speech"].max_extend == 3.0
    assert call_["padding"].start == 1.0 and call_["padding"].end == 0.0


def test_the_edges_route_sends_the_reason_and_takes_the_export_settings(
    ui_client: TestClient, proj, explained
) -> None:
    _p, seq, _ids = proj
    res = ui_client.post(
        "/api/projects/cli/edges",
        json={
            "segments": seq,
            "event_tails": "off",
            "event_window": 4,
            "tail_min": 2,
            "tail_max": 6,
            "extend_start": 1.5,
            "extend_end": 2,
        },
    )
    assert res.status_code == 200, res.text
    call_ = explained["calls"][-1]
    assert call_["event_settings"].enabled is False and call_["padding"].end == 2
    assert call_["tail"].tail_min == 2 and call_["tail"].tail_max == 6
    for body in (
        {"event_tails": "maybe"},
        {"tail_max": -1},
        {"event_window": 0},
        {"extend_end": 99},
    ):
        assert (
            ui_client.post("/api/projects/cli/edges", json={"segments": seq, **body}).status_code
            == 400
        )
    shown = ui_client.post("/api/projects/cli/edges", json={"segments": seq}).json()["edges"]
    reasons = {k: v.get("reason") for k, v in shown.items()}
    assert "event tail" in reasons.values()


# -- round 2 ----------------------------------------------------------------------------------------


def done_chunk(reason: str, evaluated: int, prompt: int) -> list[dict]:
    return [
        {"message": {"role": "assistant", "content": "a long list"}, "done": False},
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": reason,
            "eval_count": evaluated,
            "prompt_eval_count": prompt,
        },
    ]


def test_the_output_cap_is_not_a_context_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:

    def chat(lines: list[dict]) -> None:
        monkeypatch.setattr(providers.requests, "post", lambda *a, **k: _Resp(lines=lines))
        p = providers.OllamaProvider("http://h:1", "m", 50000)
        p.chat([])

    with pytest.raises(providers.OutputCapError, match="limit of 16384 tokens"):
        chat(done_chunk("length", 16384, 20000))  # a 20k prompt in 50k context
    with pytest.raises(providers.TruncatedError) as err:
        chat(done_chunk("length", 3000, 47500))  # the context ran out
    assert not isinstance(err.value, providers.OutputCapError)


def test_a_reply_at_the_output_cap_is_asked_again_shorter_without_shrinking_the_context() -> None:
    def capped(_messages: Any) -> Any:
        raise providers.OutputCapError("at its limit", 16384)

    ok = propose("Add the laugh", {"op": "add", "id": "m1"})
    fake = FakeProvider([capped, ok])
    turn = run(fake, "add the laugh")
    assert turn.status == "done", turn.error
    assert fake.requests[1]["messages"][-1]["content"] == session.SHORT_REPLY
    assert len(fake.requests[1]["messages"]) == len(fake.requests[0]["messages"]) + 1  # no shrink
    twice = run(FakeProvider([capped, capped]), "add the laugh")
    assert twice.status == "failed" and "reply limit (16384 tokens) twice" in twice.error
    assert "context_tokens" not in twice.error


@pytest.mark.parametrize(
    ("summary", "claims"),
    [
        ("Added the laugh at the start", True),
        ("A longer, colorful, top-grade montage with a steep drop-in and smooth moves", False),
        ("Cut out the crash and regraded the footage", True),
    ],
)
def test_a_claim_is_an_edit_verb_not_an_adjective_or_noun(summary: str, claims: bool) -> None:
    rows = [{"changes": []}]  # nothing happened
    assert (ops.summary_gap(summary, rows) is not None) is claims


def test_too_long_is_sent_back_too_and_a_retry_further_off_falls_back_on_the_first() -> None:
    long_add = {"op": "add", "id": "m1", "start": 10, "end": 20}
    fake = FakeProvider(
        [
            propose("Add the laugh", long_add),
            propose("Remove the jump", {"op": "remove", "id": "m2"}),
        ]
    )
    turn = run(fake, "make it 60 s")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "makes 34 s of the 60 s asked; add about 26 s more" in sent
    final = turn.view()["events"][-1]
    # the retry made 14 s: the first (34 s) is kept and topped up by code to the target
    assert final["kind"] == "proposal" and final["length"] >= 51 and final["auto"]
    over = run(FakeProvider([propose("Add the laugh", long_add)] * 2), "make it 20 s")
    assert "cut about 14 s" in over.view()["events"][0]["text"]


def test_a_model_that_answers_in_text_or_runs_out_of_rounds_gets_the_earlier_proposal() -> None:
    add = propose("Add the laugh", {"op": "add", "id": "m1"})
    text = Reply("I cannot reach it", [], {"role": "assistant", "content": "I cannot reach it"})
    turn = run(FakeProvider([add, text, text]), "make it 60 s")  # the text again after the nudge
    assert turn.status == "done" and kinds(turn) == ["rejected", "proposal"]
    lookups = [call("find_moments", query="laugh")] * session.MAX_ROUNDS
    turn = run(FakeProvider([add, *lookups]), "make it 60 s")
    assert turn.status == "done" and kinds(turn)[-1] == "proposal"


def test_a_trim_lengthens_an_edge_by_at_most_ten_seconds_per_proposal() -> None:
    def trim(*edits: dict) -> Any:
        return ops.apply_ops(
            SEQ, [{"op": "trim", "id": "c2", **e} for e in edits], CANDS, durations()
        )

    assert trim({"end_delta": 10}).error is None
    assert "at most +10 s per edge" in trim({"end_delta": 10.5}).error
    assert "at most +10 s per edge" in trim({"start": 29}).error
    assert (
        "at most +10 s per edge" in trim({"end_delta": 6}, {"end_delta": 6}).error
    )  # per proposal
    assert trim({"end_delta": -5}).error is None  # shorter is free


def test_an_add_edge_far_from_the_moment_is_ignored_and_the_rest_kept() -> None:
    def add(*extra: dict, **e: Any) -> Any:
        return ops.apply_ops(SEQ, [{"op": "add", "id": "c1", **e}, *extra], CANDS, durations())

    def edges(out: Any) -> tuple[float, float]:
        row = next(s for s in out.after if s["id"] == "c1")
        return row["start"], row["end"]

    out = add(start=0, end=30)  # the moment is 10-20: both within 10 s
    assert out.error is None and out.notes == [] and edges(out) == (0, 30)
    out = add(end=31)  # 11 s away: the moment's own end, with a note
    assert out.error is None and edges(out) == (10, 20)
    assert out.notes == ["add c1: end 31 ignored (not near the moment's 10-20); added as it is"]
    out = add({"op": "remove", "id": "c2"}, start=-10, end=15)  # negative start; rest applied
    assert out.error is None and edges(out) == (10, 15)
    assert all(s["id"] != "c2" for s in out.after)
    assert out.notes == ["add c1: start -10 ignored (not near the moment's 10-20); added as it is"]
    out = add(start=-50, end=2)  # both far away
    assert edges(out) == (10, 20) and len(out.notes) == 2 and out.ignored == ["c1"]
    assert add().ignored == [] and add(end=31).ignored == ["c1"]
    out = add(start=20)  # within the slack but not before the moment's own end: both fall back
    assert edges(out) == (10, 20) and out.notes[0].startswith("add c1: start 20 ignored (")
    out = add(start=19.95)  # under the shortest clip: only the edge given is named
    assert edges(out) == (10, 20) and out.notes[0].startswith("add c1: start 19.95 ignored (")
    early = [{"id": "e1", "source": CANDS[0]["source"], "start": 5.0, "end": 9.0, "score": 1}]
    out = ops.apply_ops(SEQ, [{"op": "add", "id": "e1", "start": -3}], early, durations())
    assert (out.after[-1]["start"], out.after[-1]["end"]) == (5, 9)  # -3 is before 0
    assert out.notes[0].startswith("add e1: start -3 ignored (")
    assert "must be a number" in add(start="x").error  # the other checks stay
    unknown = ops.apply_ops(SEQ, [{"op": "add", "id": "zz"}], CANDS, durations())
    assert "not a moment" in unknown.error


def test_a_proposal_with_an_ignored_add_edge_is_shown_with_a_note() -> None:
    bad = {"op": "add", "id": "m1", "start": -10, "end": 5}  # times relative to the moment
    turn = run(FakeProvider([propose("Add the laugh", bad)]), "add the laugh")
    final = turn.view()["events"][-1]
    assert final["kind"] == "proposal" and "notes" not in final
    assert "1 clip was added at its own length" in final["summary"]
    assert "ignored" not in final["summary"] and "m1" not in final["summary"]
    assert "ignored" not in "".join(str(e.get("text", "")) for e in turn.view()["events"][:-1])
    assert next(r["changes"] for r in final["diff"] if r["id"] == "c1")


def test_two_ignored_adds_are_one_plural_line() -> None:
    one = {"op": "add", "id": "m1", "start": -10, "end": 20}
    two = {"op": "add", "id": "m3", "end": 500}  # the crash, out of the sequence here
    proj = project(segments=[SEQ[0], SEQ[2]])
    turn = run(FakeProvider([propose("Add both", one, two)]), "add both", proj=proj)
    final = turn.view()["events"][-1]
    assert (
        "2 clips were added at their own length: the times asked did not fit." in final["summary"]
    )
    assert "ignored" not in final["summary"]


def test_a_fallback_proposal_keeps_the_edge_note_and_no_notes_key() -> None:
    bad = {"op": "add", "id": "m1", "start": -10, "end": 20}
    fake = FakeProvider([propose("Add the laugh", bad)] + [call("find_moments", query="x")] * 8)
    turn = run(fake, "make it 240 s")
    events = turn.view()["events"]
    shown = [e["text"] for e in events if e["kind"] == "rejected" and "asked" in e["text"]]
    assert shown and all("ignored" not in t and "m1" not in t for t in shown)
    assert any("1 clip was added at its own length" in t for t in shown)
    sent = fake.requests[1]["messages"][-1]["content"]  # the model keeps the tool's own note
    assert "add m1: start -10 ignored (not near the moment's 10-20)" in sent
    final = events[-1]
    assert final["kind"] == "proposal" and "notes" not in final
    assert "1 clip was added at its own length" in final["summary"]
    assert "ignored" not in final["summary"]


def test_one_past_the_end_is_the_last_position() -> None:
    out = ops.apply_ops(SEQ, [{"op": "move", "id": "c2", "to": 4}], CANDS, durations())
    assert out.error is None and [s["id"] for s in out.after][-1] == "c2"
    out = ops.apply_ops(SEQ, [{"op": "add", "id": "c1", "at": 4}], CANDS, durations())
    assert out.error is None and out.after[-1]["id"] == "c1"


def test_the_room_follows_the_exported_edges() -> None:
    table = context.MomentTable(list(CANDS), list(SEQ))
    table.durations = durations()
    table.planned = {"c2": (47.0, 98.5)}  # exported edges, not the raw 40-50
    rows = [json.loads(x) for x in context.sequence_block(table).splitlines()[1:-1]]
    assert rows[0]["room_before"] == 10.0 and rows[0]["room_after"] == 1.5


@pytest.mark.parametrize(
    "text",
    [
        "remove all the laughing clips",
        "drop every clip under 3 s",
        "reset the order",
        "clear it up",
    ],
)
def test_a_narrow_request_does_not_disable_the_remove_all_guard(text: str) -> None:
    wipe = [{"op": "remove", "id": i} for i in ("m2", "m3", "m4")]
    fake = FakeProvider([propose("Remove them all", *wipe)] * 2)
    assert "proposal" not in kinds(run(fake, text))
    for ok in ("remove all clips", "remove everything", "empty the sequence", "start over"):
        assert kinds(run(FakeProvider([propose("Remove them all", *wipe)]), ok)) == ["proposal"]


def test_malformed_json_ops_are_rejected_with_the_parse_error() -> None:
    bad = call("propose_edit", summary="Add the laugh", ops='[{"op": "add", "id": "m1"')
    fake = FakeProvider([bad, propose("Add the laugh", {"op": "add", "id": "m1"})])
    run(fake, "add the laugh")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "not valid JSON" in sent and "at position" in sent
    assert "non-empty list" not in sent


# -- round 3 ----------------------------------------------------------------------------------------


def test_a_length_is_sent_back_up_to_three_times_then_the_closest_is_offered() -> None:
    def add(end: float) -> Any:
        return propose("Add the laugh", {"op": "add", "id": "m1", "start": 10, "end": end})

    # target 240 s, the sequence is 24 s: 34, 28 and 44 s are sent back; the fourth (29 s) is taken
    fake = FakeProvider([add(20), add(14), add(30), add(15)])
    turn = run(fake, "make it 240 s")
    texts = [e["text"] for e in turn.view()["events"] if e["kind"] == "rejected"]
    assert len(texts) == 3 and "makes 34 s of the 240 s asked; add about 206 s more" in texts[0]
    assert "makes 38 s" not in texts[1] and "still" not in texts[0]
    final = turn.view()["events"][-1]
    assert final["kind"] == "proposal"
    # the closest of the four to 240 s is the 44 s one, offered instead of the fourth
    assert final["length"] > 44.0 and final["auto"]  # topped up from the 44 s one


def test_the_fallback_is_never_over_the_tolerance_and_never_one_with_a_false_summary() -> None:
    long_add = {"op": "add", "id": "m1", "start": 10, "end": 20}  # 34 s of 30 s: over the +15%? no
    fake = FakeProvider(
        [propose("Add the laugh", long_add)] * 3 + [call("find_moments", query="x")] * 8
    )
    # 34 s against 20 s is over +15%: no fallback to offer, the turn ends without a proposal
    turn = run(fake, "make it 20 s")
    assert "proposal" not in kinds(turn)
    # a proposal sent back for a false summary is no candidate
    lie = propose("Extended the jump", {"op": "add", "id": "m1"})  # short of 240 s too
    fake = FakeProvider([lie, *[call("find_moments", query="x")] * 8])
    turn = run(fake, "make it 240 s")
    offered = turn.view()["events"][-1]
    assert offered["kind"] == "proposal" and offered["summary"].startswith("Changes: 1 added")
    assert "Extended" not in offered["summary"]


def test_ops_followed_by_punctuation_are_taken_and_other_text_is_not() -> None:
    good = call("propose_edit", summary="Add the laugh", ops='[{"op": "add", "id": "m1"}].')
    assert kinds(run(FakeProvider([good]), "add the laugh")) == ["proposal"]
    junk = call("propose_edit", summary="Add the laugh", ops='[{"op": "add", "id": "m1"}] and more')
    fake = FakeProvider([junk, propose("Add the laugh", {"op": "add", "id": "m1"})])
    run(fake, "add the laugh")
    assert "text after the JSON list" in fake.requests[1]["messages"][-1]["content"]


def test_a_text_only_edit_turn_without_a_target_gets_one_nudge_toward_a_proposal() -> None:
    # #743: no length asked and no moment named, but an edit asked for
    said = Reply(
        "The jump and the crash would work well.", [], {"role": "assistant", "content": "x"}
    )
    ok = propose("Add the laugh", {"op": "add", "id": "m1"})
    fake = FakeProvider([said, ok])
    assert kinds(run(fake, "add something funny")) == ["proposal"]
    assert fake.requests[1]["messages"][-1]["content"] == session.NUDGE
    # once a turn: the answer given again is the reply
    fake = FakeProvider([said, said])
    turn = run(fake, "add something funny")
    assert kinds(turn) == ["reply"] and len(fake.requests) == 2
    assert turn.view()["events"][0]["text"] == said.text
    # a message that asks no edit gets no nudge (questions with an edit word: the table below)
    fake = FakeProvider([said])
    assert kinds(run(fake, "what is the best moment?")) == ["reply"] and len(fake.requests) == 1


# One row per branch of the edit-request check (``intent.edits``, ``intent.asks_advice``):
# each leading edit phrase and where it may stand, a request phrased as a question, and the help
# questions and statements with the same words that ask for no edit (#863, #864, #881 review).
# The route test of test_assistant_routes shows the nudge follows it.
@pytest.mark.parametrize(
    ("text", "nudged"),
    [
        ("get rid of the long pause", True),
        ("take out the menu part", True),
        ("use the laugh at 12:30", True),
        ("open with the jump", True),
        ("end with the win", True),
        ("let's start with the crash", True),
        ("ok, use the laugh then", True),
        ("can you drop the intro?", True),
        ("Can you use the laugh at 12:30?", True),
        ("how about we drop the intro?", True),
        ("could we add the laugh?", True),
        # advice and help questions, and statements, ask none
        ("should I drop the intro?", False),
        ("Can I use this for YouTube Shorts?", False),
        ("Can you use my GPU?", False),
        ("Let's start with the basics: what is a style?", False),
        ("Tell me how to use the timeline.", False),
        ("I don't know where to start with this.", False),
        ("We use OBS to record.", False),
    ],
)
def test_which_phrasings_ask_for_an_edit(text: str, nudged: bool) -> None:
    assert (
        session.Turn._asks_edit(SimpleNamespace(text=text, intent=intent.Intent.from_regex(text)))
        is nudged
    )


@pytest.mark.parametrize(
    ("msg", "nudged"),
    [
        ("could we add the laugh?", True),
        ("can we add something funny?", True),
        ("hey, can you add the laugh?", True),
        ("add the laugh, ok?", True),
        ("can you trim the intro?", True),
        ("what would you trim?", False),
        ("anything to fix?", False),
        ("should I cut the intro?", False),
    ],
)
def test_a_question_that_asks_for_an_edit_gets_the_nudge_one_that_asks_advice_not(
    msg: str, nudged: bool
) -> None:
    said = Reply(
        "The jump and the crash would work well.", [], {"role": "assistant", "content": "x"}
    )
    fake = FakeProvider([said, propose("Add the laugh", {"op": "add", "id": "m1"})])
    turn = run(fake, msg)
    assert kinds(turn) == (["proposal"] if nudged else ["reply"])
    assert (len(fake.requests) == 2) is nudged


def test_a_reply_that_announces_work_is_nudged_for_a_question_form_edit_request() -> None:
    # the question forms themselves: test_a_question_that_asks_for_an_edit_gets_the_nudge...
    msg = "make it 2 min?"
    said = Reply("Let me search for more funny moments.", [], {"role": "assistant", "content": "x"})
    fake = FakeProvider([said, propose("Add the laugh", {"op": "add", "id": "m1"})])
    run(fake, msg)  # "make it 2 min?": the 34 s proposal then goes back as short
    assert fake.requests[1]["messages"][-1]["content"] == session.NUDGE


# One row per branch of ``Turn._length_gap`` for a proposal exported at 34 s, over the claims
# of ``intent.claimed_seconds`` (``assistant_helpers.CLAIMS``).
@pytest.mark.parametrize(
    ("summary", "claimed", "flagged"), CLAIMS, ids=[summary for summary, *_ in CLAIMS]
)
def test_a_length_claim_in_a_summary_is_checked_against_the_exported_length(
    summary: str, claimed: float | None, flagged: bool
) -> None:
    gap = session.Turn._length_gap(summary, {"length": 34.0})
    assert (gap is not None) is flagged
    if flagged:
        assert "makes 34 s as exported" in gap and f"says the sequence is {claimed:.0f} s" in gap


def test_a_claim_that_fits_the_change_or_a_clip_is_not_flagged() -> None:
    # read as the sequence's, but it is the change in length or one clip's length
    assert session.Turn._length_gap("Added the laugh; now 10 s.", {"length": 34.0}) is not None
    assert (
        session.Turn._length_gap("Added the laugh; now 10 s.", {"length": 34.0}, lambda: [10.0])
        is None
    )
    # through a turn: the laugh adds 10 s (24 s to 34 s), c3 is 4 s
    for summary in ("Added the laugh; now 10 s.", "Added the laugh; it now runs 4 s."):
        event = run(FakeProvider([propose(summary, {"op": "add", "id": "m1"})]), "add the laugh")
        assert event.view()["events"][-1]["summary"] == summary
    lie = propose("Added the laugh; now about 3 minutes.", {"op": "add", "id": "m1"})
    event = run(FakeProvider([lie]), "add the laugh").view()["events"][-1]
    assert event["summary"] == "Changes: 1 added; 34 s in all."


@pytest.mark.parametrize("text", ["add the laugh", "make it 34 s"])
def test_a_wrong_length_claim_is_flagged_with_or_without_a_target(text: str) -> None:
    # 34 s as proposed: within the 34 s target, so only the claim is wrong
    lie = propose("Added the laugh; now about 3 minutes.", {"op": "add", "id": "m1"})
    turn = run(FakeProvider([lie]), text)
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal" and event["length"] == 34.0
    assert event["summary"] == "Changes: 1 added; 34 s in all."
    true = propose("Added the laugh; now about 34 s long.", {"op": "add", "id": "m1"})
    event = run(FakeProvider([true]), text).view()["events"][-1]
    assert event["summary"] == "Added the laugh; now about 34 s long."


def test_a_wrong_length_claim_goes_back_with_a_short_proposal() -> None:
    lie = propose("Added the laugh; now about 1 minute.", {"op": "add", "id": "m1"})
    fake = FakeProvider([lie, propose("Add the laugh", {"op": "add", "id": "m1"})])
    run(fake, "make it 60 s")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "makes 34 s of the 60 s asked" in sent and "says the sequence is 60 s" in sent


def test_a_summary_that_names_the_asked_length_is_taken_as_it_is() -> None:
    summary = "Added the laugh. You asked for a total of 4 minutes, but only 34 s exist."
    fake = FakeProvider([propose(summary, {"op": "add", "id": "m1"})] * 4)
    turn = run(fake, "build about 4 minutes")
    rejected = [e["text"] for e in turn.view()["events"] if e["kind"] == "rejected"]
    assert rejected and not any("summary says" in text for text in rejected)
    assert turn.view()["events"][-1]["summary"].startswith(summary)


# the four shapes of #867, with an exported length of 34 s
ASKED_AFTER = [
    "Added the laugh; now 34 s. To get 60 s overall, you would need more footage.",
    "Added the laugh, now 34 s; reaching 60 s total needs more footage.",
    "Added the laugh; now 34 s, short of 60 s overall, which you asked for.",
    "Added the laugh; now 34 s, not 60 s total, which you wanted.",
]


def test_a_wrong_claim_is_still_flagged_when_no_length_named_fits() -> None:
    summary = "Added the laugh; now 90 s, after 24 s."
    assert intent.named_seconds(summary) == [90.0, 24.0]
    assert session.Turn._length_gap(summary, {"length": 34.0}) is not None
    assert session.Turn._length_gap(summary, {"length": 24.0}) is None  # 24 s is named


def test_a_turn_with_a_summary_that_names_the_asked_length_keeps_it() -> None:
    for summary in ASKED_AFTER:
        turn = run(FakeProvider([propose(summary, {"op": "add", "id": "m1"})]), "add the laugh")
        events = turn.view()["events"]
        assert not any("summary says" in e.get("text", "") for e in events)
        assert kinds(turn) == ["proposal"] and events[-1]["length"] == 34.0
        assert events[-1]["summary"] == summary


# -- round 4 ----------------------------------------------------------------------------------------


def evaluator(snap=None):
    """``evaluate`` of ``top_up`` over the real apply path of the ops."""

    def evaluate(op_list):
        out = ops.apply_ops(SEQ, op_list, CANDS, durations(), snap=snap)
        if out.error:
            return None
        total = sum(r["end"] - r["start"] for r in out.after)
        return {"ops": op_list, "after": out.after, "diff": out.diff, "length": total}

    return evaluate


def fill(target: float, searched=(), snap=None, extra_cands=()):
    start = {"ops": [], "after": [dict(r) for r in SEQ], "diff": [], "length": 24.0}
    return topup.top_up(
        start,
        target=target,
        tolerance=0.15,
        evaluate=evaluator(snap),
        before=SEQ,
        candidates={c["id"]: c for c in [*CANDS, *extra_cands]},
        searched=list(searched),
        durations=durations(),
        phrase_end=lambda _s, t: t + 3 if t == 9.0 else t,  # only c3 ends in speech
    )


def test_topup_lengthens_the_clips_first_the_ones_cut_mid_speech_then_adds_searched_moments() -> (
    None
):
    got = fill(60, searched=[["c1"]])
    assert got is not None and got.lengthened[0] == "c3"  # ends in speech: first
    assert set(got.lengthened) == {"c3", "c2", "x9"} and got.added == ["c1"]
    ends = {r["id"]: r["end"] for r in got.checked["after"]}
    assert ends["c2"] <= 60.0 and ends["x9"] <= 80.0  # at most +10 s per edge
    assert got.reached and 51 <= got.checked["length"] <= 69  # within 15%, none over
    extra = got.checked["ops"]
    assert all(op["auto"] is True for op in extra) and len(extra) == 4  # labelled auto ops


def test_topup_snaps_a_lengthened_end_and_never_goes_past_the_cap_or_the_source() -> None:
    got = fill(40, snap=lambda _s, t: t + 3.0)
    assert got is not None
    ends = {r["id"]: r["end"] for r in got.checked["after"]}
    assert ends["c3"] == 19.0  # 9 + 10 asked, a snap 3 s on stays within the +10 s cap
    far = fill(500)
    assert far is not None and not far.reached  # +10 s per edge is all there is: say so
    assert {r["id"]: r["end"] for r in far.checked["after"]} == {"c2": 60.0, "c3": 19.0, "x9": 80.0}


def test_topup_does_not_overshoot_and_uses_only_this_turns_searches() -> None:
    assert fill(30, snap=lambda _s, t: t + 10.0).checked["length"] <= 34.5  # the cap holds
    assert fill(30).checked["length"] <= 34.5
    nothing = fill(200)  # lengthening alone; c1 was never searched for
    assert nothing is not None and nothing.added == []
    overlap = {"id": "c9", "source": A, "start": 41.0, "end": 49.0, "label": "same place"}
    got = fill(80, searched=[["c2", "c9", "c1"]], extra_cands=[overlap])
    assert got.added == ["c1"]  # c2 is in the sequence and c9 overlaps it


def test_topup_does_nothing_for_a_sequence_that_is_long_enough() -> None:
    assert fill(25) is None


def test_a_short_final_proposal_is_filled_in_the_proposal_the_user_reviews() -> None:
    add = propose("Add the laugh", {"op": "add", "id": "m1"})
    fake = FakeProvider([call("find_moments", query="crash laugh"), add, add, add, add])
    turn = run(fake, "make it 70 s")
    event = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert event["auto"]["reached"] and 59.5 <= event["length"] <= 80.5
    assert "Auto-filled to reach ~1:10" in event["summary"]
    auto_rows = [r for r in event["diff"] if r.get("auto")]
    assert auto_rows and all(op.get("auto") for op in event["ops"][1:])
    again = ops.apply_ops(SEQ, event["ops"], CANDS, durations())  # the normal apply path
    assert again.error is None and again.after == event["after"]
    assert (
        f"{len(event['auto']['lengthened']) + len(event['auto']['added'])} auto-filled"
        in (turn.record()["reply"])
    )


def test_without_searches_the_fill_lengthens_only_and_says_how_far_it_got() -> None:
    add = propose("Add the laugh", {"op": "add", "id": "m1"})
    turn = run(FakeProvider([add] * 4), "make it 240 s")
    event = turn.view()["events"][-1]
    assert event["auto"]["added"] == [] and event["auto"]["reached"] is False
    assert "Auto-filled towards ~4:00" in event["summary"]


# summary claims about order (T3)
def test_sorted_by_time_over_added_clips_is_not_a_move_claim() -> None:
    added = [{"changes": ["added"]}, {"changes": ["added"]}]
    assert ops.summary_gap("Added two clips, sorted by time", added) is None
    assert ops.summary_gap("Sorted by score", [{"changes": []}]) is not None
    assert ops.summary_gap("Sorted by score", [{"changes": ["moved"]}]) is None
    assert ops.summary_gap("Moved the crash first", added) is not None


# a position out of range appends (T4)
@pytest.mark.parametrize("at", [0, 4, 9])
def test_an_add_at_a_position_out_of_range_is_appended(at: int) -> None:
    out = ops.apply_ops(SEQ, [{"op": "add", "id": "c1", "at": at}], CANDS, durations())
    assert out.error is None and out.after[-1]["id"] == "c1"
    empty = ops.apply_ops([], [{"op": "add", "id": "c1", "at": at}], CANDS, durations())
    assert empty.error is None and [r["id"] for r in empty.after] == ["c1"]


@pytest.mark.parametrize("at", [-1, 1.5, "two", "-1", "1.5", True])
def test_an_add_at_a_negative_or_odd_position_is_still_rejected(at: Any) -> None:
    out = ops.apply_ops(SEQ, [{"op": "add", "id": "c1", "at": at}], CANDS, durations())
    assert out.error and "at must be a position" in out.error


# -- round 5 ----------------------------------------------------------------------------------------


def test_a_proposal_that_removes_half_the_clips_unasked_is_rejected_and_never_a_base() -> None:
    drop = [{"op": "remove", "id": "m2"}, {"op": "remove", "id": "m3"}]  # 2 of 3 rows
    fake = FakeProvider([propose("Fresh start", *drop), propose("Fresh start", *drop)])
    turn = run(fake, "Create a new sequence of beauty shots")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "you removed 2 of 3 clips; the user didn't ask to remove any" in sent
    assert "proposal" not in kinds(turn)  # nothing to keep as a fallback or to fill up
    ok = run(FakeProvider([propose("Take them out", *drop)]), "remove the jump and the crash")
    assert kinds(ok) == ["proposal"]
    one = run(FakeProvider([propose("Drop one", {"op": "remove", "id": "m2"})]), "tidy up")
    assert kinds(one) == ["proposal"]  # under half


def test_adds_take_one_hit_from_each_search_in_turn() -> None:
    cands = [
        {"id": f"n{i}", "source": A, "start": 82.0 + 2 * i, "end": 83.5 + 2 * i, "label": "x"}
        for i in range(1, 7)
    ]
    start = {"ops": [], "after": [dict(r) for r in SEQ], "diff": [], "length": 24.0}

    def evaluate(op_list):
        out = ops.apply_ops(SEQ, op_list, [*CANDS, *cands], durations())
        total = sum(r["end"] - r["start"] for r in out.after) if not out.error else 0
        return (
            None if out.error else {"ops": op_list, "after": out.after, "diff": [], "length": total}
        )

    got = topup.top_up(
        start,
        target=60,
        tolerance=0.15,
        evaluate=evaluate,
        before=SEQ,
        candidates={c["id"]: c for c in [*CANDS, *cands]},
        searched=[["n1", "n2", "n3"], ["n4", "n5"], ["n1", "n6"]],  # beauty, skiing, dialogue
        durations=durations(),
    )
    assert got is not None and got.added == ["n1", "n4"]  # the first of each search in turn
    assert list(topup._round_robin([["a", "b", "c"], ["d"], ["a", "e"]])) == [
        "a",
        "d",
        "b",
        "e",
        "c",
    ]


def test_the_gap_is_split_between_lengthening_and_adding() -> None:
    got = fill(60, searched=[["c1"]], extra_cands=[])
    assert got is not None
    order = [("trim" if op["op"] == "trim" else "add", op["id"]) for op in got.checked["ops"]]
    assert order[0] == ("trim", "c3")  # the clip cut mid-speech, 4 s long: first
    assert order[1] == ("add", "c1")  # then a moment before the next lengthening
    assert order[2][0] == "trim"
    assert got.reached and got.checked["length"] <= 69
    # not every clip got +10 s before the add: the target was reached with one clip untouched
    near = fill(50, searched=[["c1"]])
    assert near is not None and len(near.lengthened) < 3 and near.added == ["c1"]


# -- round 6 ----------------------------------------------------------------------------------------


def kinded(i: str, kind: str, score: int, start: float) -> dict[str, Any]:
    return {
        "id": i,
        "source": A,
        "start": start,
        "end": start + 4,
        "score": score,
        "label": i,
        "kind": kind,
    }


KINDS = [
    kinded("c2", "view", 70, 40.0),
    kinded("c3", "speed", 60, 5.0),
    kinded("v1", "view", 90, 80.0),
    kinded("v2", "view", 50, 86.0),
    kinded("s1", "speed", 70, 92.0),
    kinded("l1", "laugh", 99, 20.0),  # a kind the sequence does not have
]
KSEQ = [
    {"id": "c2", "source": A, "start": 40.0, "end": 44.0, "label": "c2"},
    {"id": "c3", "source": B, "start": 5.0, "end": 9.0, "label": "c3"},
]


def test_kind_groups_are_the_best_unused_moments_of_each_kind_in_the_sequence() -> None:
    cands = {c["id"]: c for c in KINDS}
    groups = topup.kind_groups(KSEQ, cands, lambda c: c["kind"])
    assert groups == [["v1", "v2"], ["s1"]]  # view, speed; laugh is not in the sequence
    assert topup.kind_groups([], cands, lambda c: c["kind"]) == [
        ["l1", "v1", "c2", "s1", "c3", "v2"]
    ]
    assert topup.kind_groups(KSEQ, {}, lambda c: c.get("kind", "")) == []


def test_without_searches_the_fill_adds_best_scoring_moments_by_the_kinds_present() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    short = propose("Lengthen the jump", {"op": "trim", "id": "m1", "end_delta": 1})
    turn = run(FakeProvider([short] * 4), "make it 40 s", proj=p)
    event = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert event["auto"]["added"][:2] == ["v1", "s1"]  # one of each kind in turn, best first
    assert "l1" not in event["auto"]["added"] and event["auto"]["reached"]
    assert 34 <= event["length"] <= 46


def test_with_searches_the_fill_still_goes_by_the_searches() -> None:
    laugh = [*KINDS[:-1], {**KINDS[-1], "label": "laugh"}]
    p = session.Project(laugh, list(KSEQ), durations(), "", "key0")
    short = propose("Lengthen the jump", {"op": "trim", "id": "m1", "end_delta": 1})
    turn = run(
        FakeProvider([call("find_moments", query="laugh"), *[short] * 4]), "make it 40 s", proj=p
    )
    event = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert "l1" in event["auto"]["added"] and "v1" not in event["auto"]["added"]


def text_reply(text: str) -> Reply:
    return Reply(text, [], {"role": "assistant", "content": text})


def test_a_turn_that_ends_in_text_gets_a_labelled_fill_to_review() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    said = text_reply("I would add a few more views.")
    turn = run(FakeProvider([said, said]), "make it 40 s", proj=p)  # again after the nudge
    assert kinds(turn) == ["reply", "proposal"]  # the text stays
    event = turn.view()["events"][1]
    assert "(the assistant didn't propose an edit)" in event["summary"]
    assert event["summary"].startswith("Auto-filled to reach ~0:40")
    assert event["ops"] and all(op["auto"] is True for op in event["ops"])
    assert all(row.get("auto") for row in event["diff"] if row["changes"])
    again = ops.apply_ops(KSEQ, event["ops"], KINDS, durations())  # the normal apply path
    assert again.error is None and again.after == event["after"]
    assert turn.status == "done"


def test_the_rounds_running_out_gets_the_fill_too() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    lookups = [call("find_moments", query="v1")] * session.MAX_ROUNDS
    turn = run(FakeProvider(lookups), "make it 40 s", proj=p)
    assert turn.status == "done" and kinds(turn)[-1] == "proposal"
    assert "didn't propose an edit" in turn.view()["events"][-1]["summary"]


def test_no_fill_for_a_question_a_long_enough_sequence_or_no_target() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    said = text_reply("It is 8 s now.")
    assert kinds(run(FakeProvider([said]), "can it be 40 s long?", proj=p)) == ["reply"]
    # a length asked for gets the nudge: the model gives its answer again
    assert kinds(run(FakeProvider([said, said]), "make it 8 s", proj=p)) == ["reply"]
    assert kinds(run(FakeProvider([said]), "what is in it?", proj=p)) == ["reply"]


@pytest.mark.parametrize(
    ("msg", "request_"),
    [
        ("could we make it 40 s?", True),
        ("could we add the laugh to make it 40 s?", True),
        ("make it 40 s, ok?", True),
        ("make it 40 s", True),
        ("should I make it 40 s?", False),
        ("what would you add to make it 40 s?", False),
        ("can it be 40 s long?", False),
    ],
)
def test_the_nudge_and_the_fill_offer_read_a_question_the_same_way(
    msg: str, request_: bool
) -> None:
    # #866: one rule for both; a request gets the nudge and then the fill, advice gets neither
    assert intent.asks_advice(msg) is not request_
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    said = text_reply("It is 8 s now.")
    fake = FakeProvider([said, said])
    turn = run(fake, msg, proj=p)
    assert turn._asks_edit() is request_
    assert (len(fake.requests) == 2) is request_  # the nudge
    assert kinds(turn) == (["reply", "proposal"] if request_ else ["reply"])  # the fill


# -- review fixes (PR #737) ---------------------------------------------------------------------------


def test_a_phrase_end_far_away_leaves_the_end_and_a_trim_never_passes_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain = words(*[(10 + i * 0.5, 10.4 + i * 0.5) for i in range(240)])  # 120 s of speech
    monkeypatch.setattr(edges.sources, "source_words", lambda _src, _lang=None: chain)
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    assert planner.phrase_end(A, 20.0) == 20.0  # the phrase ends over max_extend later
    seq = [{"id": "c1", "source": A, "start": 10.0, "end": 20.0, "label": "x"}]
    out = ops.apply_ops(
        seq,
        [{"op": "trim", "id": "c1", "end_delta": 2}],
        CANDS,
        durations(),
        snap=planner.phrase_end,
    )
    assert out.error is None and out.after[0]["end"] == 22.0
    far = lambda _s, t: t + 50  # noqa: E731
    out = ops.apply_ops(
        seq, [{"op": "trim", "id": "c1", "end_delta": 2}], CANDS, durations(), snap=far
    )
    assert out.after[0]["end"] == 30.0  # first end 20 + MAX_GROW_S


def test_a_length_below_the_sequence_may_remove_half_the_clips() -> None:
    drop = [{"op": "remove", "id": "m3"}, {"op": "remove", "id": "m4"}]  # leaves the 10 s jump
    fake = FakeProvider([propose("Take them out", *drop)])
    turn = run(fake, "cut it to 10 s")
    assert kinds(turn) == ["proposal"]
    # no length asked: the guard stays
    fake = FakeProvider([propose("Take them out", *drop)] * 2)
    assert "proposal" not in kinds(run(fake, "make the montage better"))
    wipe = [{"op": "remove", "id": i} for i in ("m2", "m3", "m4")]
    fake = FakeProvider([propose("Take them out", *wipe)] * 2)
    assert "proposal" not in kinds(run(fake, "cut it to 5 s"))  # every clip: still refused


def test_a_proposal_far_over_the_length_is_never_shown_after_the_send_backs() -> None:
    big = propose("Add the laugh", {"op": "add", "id": "m1", "start": 0, "end": 30})  # 54 s
    turn = run(FakeProvider([big] * 6), "make it 20 s")
    assert "proposal" not in kinds(turn)
    assert [e["kind"] for e in turn.view()["events"]].count("rejected") >= 4


def test_a_trim_after_an_add_in_the_same_proposal_keeps_the_cap() -> None:
    both = [
        {"op": "add", "id": "c1"},
        {"op": "trim", "id": "c1", "end_delta": 25},
    ]
    out = ops.apply_ops(SEQ, both, CANDS, durations())
    assert out.error is not None and "at most +10 s per edge" in out.error


def test_a_failed_plan_is_not_cached_and_one_bad_source_keeps_only_its_rows_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planning
) -> None:
    def probe(path: Path) -> Path:
        if path.name == Path(B).name:
            raise OSError("unreadable")
        return path

    monkeypatch.setattr(edges, "probe", probe)
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    got = planner.plan(SEQ)
    assert got["c2"] == (39.5, 51.5) and got["x9"] == (59.5, 71.5)  # planned
    assert got["c3"] == (5.0, 9.0)  # the unreadable source: raw
    assert [m["id"] for m in planning["calls"][0]["moments"]] == ["c2", "x9"]
    planner.plan(SEQ)
    assert len(planning["calls"]) == 2  # not cached
    monkeypatch.setattr(edges, "probe", lambda p: p)
    assert planner.plan(SEQ)["c3"] == (4.5, 10.5)  # the source is back
    planner.plan(SEQ)
    assert len(planning["calls"]) == 3  # a whole plan is


def test_a_source_that_changed_is_planned_again(tmp_path: Path, planning) -> None:
    src = tmp_path / Path(A).name
    src.write_bytes(b"x")
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    planner.plan(SEQ)
    src.write_bytes(b"xy")
    planner.plan(SEQ)
    assert len(planning["calls"]) == 2


def test_the_edge_plan_of_a_deleted_user_style_reads_its_recorded_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A style missing from the library: the plan uses the base highlights.json records; an
    older file with none falls back to auto's style for unclear footage (action), and a file
    without a style uses its style_base or detection (#1002)."""
    seen: list[str] = []

    def stop(*_a, **_kw):
        raise RuntimeError("stop")

    tails = edges.TailSettings.from_style

    def from_style(style, **kw):
        seen.append(style.name)
        return tails(style, **kw)

    monkeypatch.setattr(edges.TailSettings, "from_style", staticmethod(from_style))
    monkeypatch.setattr(edges, "probe", lambda _p: object())
    monkeypatch.setattr(edges, "plan_edges", stop)
    row = {"id": "x", "source": "a.mp4", "start": 1.0, "end": 3.0}
    files = (
        {"style": "gone", "style_base": "commentary"},
        {"style": "gone"},
        {},
        {"style_base": "sport"},
        {"detection": {"style": "funny"}},
    )
    for data in files:
        (tmp_path / "highlights.json").write_text(json.dumps(data), encoding="utf-8")
        plan = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
        with pytest.raises(RuntimeError, match="stop"):
            plan._plan([row], True, True, edges.ExportOptions())
    assert seen == ["commentary", "action", "action", "sport", "funny"]


# -- a request to trim time is answered with trims, not removals (#1354) ---------------------------

# six invented clips of 10 s on one source: m4..m9 (no analysis moment, so after m1..m3)
SIX = [
    {"id": f"r{n}", "source": A, "start": 15.0 * n, "end": 15.0 * n + 10.0, "label": f"part {n}"}
    for n in range(6)
]
TRIM_NOTE = "but the user asked to trim time, not to remove clips"


def read_as(**fields: Any) -> Reply:
    """The intent reader's reply: nothing asked, with ``fields`` changed."""
    flags = dict.fromkeys(intent_reader.FLAGS, False)
    v = intent_reader.INTENT_VERSION
    return Reply(json.dumps({"v": v, "target_seconds": None, **flags, **fields}))


def trim_turn(
    text: str, *proposals: Any, segments: list[dict[str, Any]] = SIX, **read: Any
) -> tuple[session.Turn, FakeProvider]:
    """A turn of ``text`` with the model's reading ``read`` (first request) and ``proposals``."""
    fake = FakeProvider([read_as(edit=True, **read), *proposals])
    turn = session.Turn(
        fake, project(segments), text, reader=intent_reader.IntentReader(fake, deadline=5)
    )
    turn.start()
    assert turn.done.wait(10)
    return turn, fake


def test_a_trim_answered_by_removing_clips_goes_back_once_for_edge_trims() -> None:
    drop = propose(
        "Cut the first 5 minutes", {"op": "remove", "id": "m4"}, {"op": "remove", "id": "m5"}
    )
    trims = propose(
        "Trimmed the start",
        {"op": "trim", "id": "m4", "start_delta": 6.0},
        {"op": "trim", "id": "m5", "start_delta": 4.0},
    )
    # the model reads a removal, the regexes keep it out: "trim" takes time off
    turn, fake = trim_turn("trim the first 5 minutes", drop, trims, remove=True)
    assert turn.status == "done", turn.error
    assert turn.intent.trims_time and not turn.intent.remove
    assert kinds(turn) == ["rejected", "proposal"]
    back = fake.requests[2]["messages"][-1]["content"]
    assert (
        "You removed 2 clips (m4, m5), but the user asked to trim time, not to remove clips. "
        "Trim clip edges inward instead (trim with start_delta > 0 or end_delta < 0); remove a "
        "clip only when the time to cut covers all of it. Propose again."
    ) in back
    line = turn.view()["events"][0]["text"]  # the page's line: plain, no short ids
    assert line == (
        "Sent back: it removed 2 clips where you asked to trim time; asked for edge trims instead."
    )
    assert "m4" not in line and TRIM_NOTE not in line
    changes = [row["changes"] for row in turn.view()["events"][1]["diff"]]
    assert ["shortened"] in changes and ["removed"] not in changes


def test_a_removal_sent_back_for_trims_is_offered_when_the_model_then_answers_in_text() -> None:
    drop = propose("Shortened it", {"op": "remove", "id": "m4"}, {"op": "remove", "id": "m5"})
    turn, _ = trim_turn("shorten it", drop, Reply("Done."), Reply("Done."))
    assert turn.status == "done", turn.error
    shown = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert len(shown) == 1 and kinds(turn)[0] == "rejected"
    assert [r["changes"] for r in shown[0]["diff"] if r["changes"]] == [["removed"]] * 2


def test_the_kept_removal_is_offered_when_it_is_closer_to_the_length_than_a_later_try() -> None:
    drop = propose("Cut a clip", {"op": "remove", "id": "m4"})  # 50 s of 55: kept, sent back
    deep = [{"op": "trim", "id": f"m{n}", "start_delta": 4.0} for n in range(4, 10)]
    over = propose("Trimmed every clip", *deep)  # 36 s of 55: sent back for its length
    turn, fake = trim_turn("trim it to 55 s", drop, over, Reply("Done."), Reply("Done."))
    assert turn.status == "done", turn.error
    assert turn.intent.target_seconds == 55 and turn.intent.trims_time
    assert "makes 36 s of the 55 s asked" in fake.requests[3]["messages"][-1]["content"]
    shown = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert len(shown) == 1 and shown[0]["length"] == 50.0
    assert [r["changes"] for r in shown[0]["diff"] if r["changes"]] == [["removed"]]


def test_one_removed_clip_is_named_in_the_singular() -> None:
    drop = propose("Cut 2 minutes from the intro", {"op": "remove", "id": "m4"})
    turn, fake = trim_turn("cut 2 minutes from the intro", drop, drop)
    assert kinds(turn) == ["rejected", "proposal"]
    assert "You removed 1 clip (m4), but" in fake.requests[2]["messages"][-1]["content"]


def test_a_removal_with_a_trim_or_the_same_removal_again_is_accepted() -> None:
    both = propose(
        "Trim 15 seconds",
        {"op": "remove", "id": "m4"},
        {"op": "trim", "id": "m5", "end_delta": -5.0},
    )
    turn, _ = trim_turn("trim 15 seconds", both)
    assert kinds(turn) == ["proposal"]
    drop = propose("Shortened it", {"op": "remove", "id": "m4"}, {"op": "remove", "id": "m6"})
    turn, fake = trim_turn("shorten it", drop, drop)
    assert kinds(turn) == ["rejected", "proposal"]  # once a turn: the second try stands
    assert sum(TRIM_NOTE in str(m.get("content")) for m in fake.requests[-1]["messages"]) == 1


CRASH_ONLY = [{"op": "remove", "id": "m3"}]
JUMP_ONLY = [{"op": "remove", "id": "m3"}, {"op": "remove", "id": "m4"}]


@pytest.mark.parametrize(
    ("text", "read", "ops_"),
    [
        ("remove the crash", {"remove": True}, CRASH_ONLY),  # a removal asked for
        ("cut the crash", {}, CRASH_ONLY),  # a bare cut is no trim of time
        ("cut it to 10 s", {"target_seconds": 10}, JUMP_ONLY),  # well under the sequence's
        ("trim it to 10 s", {"target_seconds": 10}, JUMP_ONLY),
    ],
)
def test_a_removal_the_message_asks_for_is_not_sent_back_as_a_trim(
    text: str, read: dict, ops_: list[dict[str, Any]]
) -> None:
    turn, fake = trim_turn(text, propose("Removed", *ops_), segments=SEQ, **read)
    assert kinds(turn) == ["proposal"], turn.view()["events"]
    assert not any(TRIM_NOTE in str(m.get("content")) for r in fake.requests for m in r["messages"])


# -- the time a trim asks to cut is checked: sent back when the proposal cuts another amount ------

CUT_NOTE = "the user asked to cut"


def shave(seconds: float, ids: range = range(4, 10)) -> list[dict[str, Any]]:
    """End trims of ``seconds`` each on the clips ``m<ids>`` of :data:`SIX`."""
    return [{"op": "trim", "id": f"m{n}", "end_delta": -seconds} for n in ids]


def test_a_trim_that_cuts_too_little_goes_back_with_the_amounts_and_the_next_is_taken() -> None:
    little = propose("Trimmed the first clip", {"op": "trim", "id": "m4", "start_delta": 5.0})
    turn, fake = trim_turn("trim 30 seconds", little, propose("Shaved every clip", *shave(5.0)))
    assert turn.status == "done", turn.error
    assert turn.intent.cut_seconds == 30 and turn.intent.target_seconds is None
    assert kinds(turn) == ["rejected", "proposal"]
    back = fake.requests[2]["messages"][-1]["content"]
    assert (
        "This proposal cuts 5 s; the user asked to cut 30 s. Trim clip edges further and propose "
        "again."
    ) in back
    assert turn.view()["events"][0]["text"] == (
        "Sent back: it cut 5 s of the 30 s you asked to cut; asked for more."
    )
    assert turn.view()["events"][1]["length"] == 30.0
    # the model is shown no length for a cut: the amount stays the user's words
    assert "asked for about" not in fake.requests[1]["messages"][1]["content"]


def test_a_trim_within_the_tolerance_of_the_cut_is_taken() -> None:
    turn, fake = trim_turn("trim 30 seconds", propose("Shaved every clip", *shave(4.5)))  # 27 s
    assert kinds(turn) == ["proposal"]
    assert not any(CUT_NOTE in str(m.get("content")) for r in fake.requests for m in r["messages"])


def test_a_trim_that_cuts_too_much_goes_back_for_less() -> None:
    much = propose("Shaved every clip", *shave(5.0))  # 30 s of 20
    turn, fake = trim_turn(
        "trim 20 seconds", much, propose("Shaved four", *shave(5.0, range(4, 8)))
    )
    assert kinds(turn) == ["rejected", "proposal"]
    assert (
        "This proposal cuts 30 s; the user asked to cut 20 s. Trim clip edges less and propose "
        "again."
    ) in fake.requests[2]["messages"][-1]["content"]
    assert turn.view()["events"][0]["text"] == (
        "Sent back: it cut 30 s of the 20 s you asked to cut; asked for less."
    )
    assert turn.view()["events"][1]["length"] == 40.0


def test_a_text_reply_after_the_cut_send_backs_offers_the_closest_that_cuts_enough() -> None:
    little = propose("Trimmed one clip", {"op": "trim", "id": "m4", "end_delta": -5.0})  # 5 s
    much = propose("Shaved every clip", *shave(5.0))  # 30 s of 20: cuts enough
    turn, _ = trim_turn("trim 20 seconds", little, much, Reply("Done."), Reply("Done."))
    assert turn.status == "done", turn.error
    shown = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert kinds(turn)[:2] == ["rejected", "rejected"]
    assert len(shown) == 1 and shown[0]["length"] == 30.0  # never the one that cuts too little


def test_a_removal_that_cuts_too_little_gets_both_notes_and_both_page_lines() -> None:
    drop = propose("Cut a clip", {"op": "remove", "id": "m4"})  # 10 s of 30
    turn, fake = trim_turn("trim 30 seconds", drop, propose("Shaved every clip", *shave(5.0)))
    assert kinds(turn) == ["rejected", "proposal"]
    back = fake.requests[2]["messages"][-1]["content"]
    assert TRIM_NOTE in back and "This proposal cuts 10 s; the user asked to cut 30 s." in back
    assert turn.view()["events"][0]["text"] == (
        "Sent back: it removed 1 clip where you asked to trim time; asked for edge trims instead. "
        "Sent back: it cut 10 s of the 30 s you asked to cut; asked for more."
    )


def test_the_cut_send_backs_stop_after_max_length_backs() -> None:
    little = propose("Trimmed one clip", {"op": "trim", "id": "m4", "end_delta": -5.0})
    turn, _ = trim_turn("trim 30 seconds", *[little] * (proposing.MAX_LENGTH_BACKS + 1))
    assert kinds(turn) == ["rejected"] * proposing.MAX_LENGTH_BACKS + ["proposal"]


# 32 invented clips of 27 s on one long source (864 s): m4..m35
LONG_SRC = "/v/long.mp4"
LONG = [
    {"id": f"l{n}", "source": LONG_SRC, "start": 30.0 * n, "end": 30.0 * n + 27.0, "label": "x"}
    for n in range(32)
]


def long_turn(text: str, *proposals: Any, segments: list[dict[str, Any]] = LONG, **read: Any):
    fake = FakeProvider([read_as(edit=True, **read), *proposals])
    p = session.Project(
        list(CANDS),
        list(segments),
        ops.Durations({A: 100.0, LONG_SRC: 2000.0}, lambda _p: None),
        "",
        "k",
    )
    turn = session.Turn(fake, p, text, reader=intent_reader.IntentReader(fake, deadline=5))
    turn.start()
    assert turn.done.wait(10)
    return turn, fake


def test_the_first_minutes_cut_exactly_by_removals_and_one_trim_are_taken_at_once() -> None:
    # as a hosted model answers: pos 1-11 removed (297 s) and pos 12's start moved 3 s later
    ops_ = [{"op": "remove", "id": f"m{n}"} for n in range(4, 15)]
    ops_.append({"op": "trim", "id": "m15", "start_delta": 3.0})
    turn, fake = long_turn("trim the first 5 minutes", propose("Cut the first 5 minutes", *ops_))
    assert turn.status == "done", turn.error
    assert turn.intent.cut_seconds == 300
    assert kinds(turn) == ["proposal"] and turn.view()["events"][0]["length"] == 564.0
    assert len(fake.requests) == 2  # the reader and the one proposal: nothing sent back


@pytest.mark.parametrize(
    ("text", "read", "segments", "ops_", "length_"),
    [
        ("remove m5", {"remove": True}, SIX, [{"op": "remove", "id": "m5"}], 50.0),
        (
            "cut it to 2 minutes",
            {"target_seconds": 120},
            LONG[:6],
            [{"op": "remove", "id": "m4"}, {"op": "remove", "id": "m5"}],
            108.0,
        ),
        ("make it 30 s longer", {}, SIX, [{"op": "trim", "id": "m4", "end_delta": 5.0}], 65.0),
    ],
)
def test_a_message_that_asks_no_cut_is_not_checked_for_one(
    text: str,
    read: dict,
    segments: list[dict[str, Any]],
    ops_: list[dict[str, Any]],
    length_: float,
) -> None:
    turn, fake = long_turn(text, propose("Done", *ops_), segments=segments, **read)
    assert turn.intent.cut_seconds is None
    assert kinds(turn) == ["proposal"], turn.view()["events"]
    assert turn.view()["events"][0]["length"] == length_
    assert not any(CUT_NOTE in str(m.get("content")) for r in fake.requests for m in r["messages"])


def test_a_retry_that_cuts_too_little_loses_to_the_closer_cut_sent_back() -> None:
    near = propose("Shaved five clips", *shave(8.0, range(4, 9)))  # 40 s of 30: sent back
    little = propose("Trimmed one clip", {"op": "trim", "id": "m4", "end_delta": -5.0})
    turn, _ = trim_turn("trim 30 seconds", near, little, little, little)
    assert turn.status == "done", turn.error
    shown = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert kinds(turn) == ["rejected"] * proposing.MAX_LENGTH_BACKS + ["proposal"]
    assert len(shown) == 1 and shown[0]["length"] == 20.0  # the 40 s cut, not the last 5 s one


def test_removals_that_already_cut_the_asked_time_are_not_sent_back_for_trims() -> None:
    ops_ = [{"op": "remove", "id": f"m{n}"} for n in range(4, 15)]  # pos 1-11: 297 s of 300
    turn, fake = long_turn("trim the first 5 minutes", propose("Cut the first 5 minutes", *ops_))
    assert turn.status == "done", turn.error
    assert kinds(turn) == ["proposal"] and len(fake.requests) == 2


def test_a_small_cut_has_a_floor_of_slack_for_the_export_plan() -> None:
    # 8.4 s of 10: off by 1.6 s, over 15% of the cut (1.5 s) but within CUT_SLACK_MIN_S
    end = propose("Trimmed the end", {"op": "trim", "id": "m9", "end_delta": -8.4})
    turn, fake = trim_turn("trim 10 s off the end", end)
    assert proposing.CUT_SLACK_MIN_S == 2.0
    assert kinds(turn) == ["proposal"]
    assert not any(CUT_NOTE in str(m.get("content")) for r in fake.requests for m in r["messages"])


# 8 invented clips of 60 s on the long source (480 s): m4..m11
EIGHT = [
    {"id": f"e{n}", "source": LONG_SRC, "start": 70.0 * n, "end": 70.0 * n + 60.0, "label": "x"}
    for n in range(8)
]


def test_a_cut_of_half_the_sequence_or_more_may_remove_half_the_clips() -> None:
    ops_ = [{"op": "remove", "id": f"m{n}"} for n in range(4, 9)]  # 5 of 8 clips: 300 s
    turn, fake = long_turn(
        "trim the first 5 minutes", propose("Cut the first 5 minutes", *ops_), segments=EIGHT
    )
    assert turn.status == "done", turn.error
    assert kinds(turn) == ["proposal"] and turn.view()["events"][0]["length"] == 180.0
    assert len(fake.requests) == 2
    # a cut under half the sequence still may not
    turn, _ = long_turn("trim 2 minutes", propose("Cut", *ops_), segments=EIGHT)
    assert kinds(turn)[0] == "rejected" and "proposal" not in kinds(turn)
    assert "didn't ask to remove any" in turn.view()["events"][0]["text"]
