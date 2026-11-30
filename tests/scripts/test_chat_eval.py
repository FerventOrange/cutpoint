"""``scripts/chat_eval.py``, the golden regression eval of AI Chat: its checks, the cases file
and fixtures, the compare mode and the runner through the real turn routes with a scripted
provider."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import FakeProvider, call
from conftest import load_script, set_config
from cutpoint.assistant import providers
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


def test_evaluate_fails_a_turn_that_did_not_finish() -> None:
    bad = outcome(None, status="failed", error="model timed out")
    assert ce.evaluate({"outcome": "proposal"}, bad) == {"turn": "failed: model timed out"}
    good = ce.evaluate({"outcome": "proposal"}, outcome(["h001"]))
    assert good == {"turn": None, "outcome": None}


# -- cases and fixtures ---------------------------------------------------------------------------
def test_cases_file_is_valid_and_covers_every_group() -> None:
    cases = ce.load_cases()
    assert 50 <= len(cases) <= 100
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
    }
    scalpel = [c for c in cases if c["group"] == "scalpel"]
    assert scalpel and all(c.get("xfail") and "scalpel" in c["tags"] for c in scalpel)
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
    assert ce.validate_case({**good, "expect": {"outcome": "maybe"}})[0].startswith("x: outcome")
    assert ce.validate_case({**good, "expect": {"keep": ["h999"]}}) == [
        "x: keep names unknown moment 'h999'"
    ]
    assert "valid pattern" in ce.validate_case({**good, "expect": {"reply_match": "("}})[0]
    assert ce.validate_case({**good, "xfail": ""}) == ["x: xfail must give the reason"]
    assert ce.validate_case({**good, "extra": 1}) == ["x: unknown key 'extra'"]
    f = tmp_path / "cases.json"
    f.write_text(json.dumps({"cases": [good, good]}), "utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        ce.load_cases(f)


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
        for seq in meta["sequences"].values():
            assert set(seq) <= ids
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
    """Both read their kill feed with a player tag; only War Thunder credits kills (#1072)."""
    from cutpoint import selfcheck  # noqa: PLC0415

    def load(name: str, f: str) -> Any:
        return json.loads((ce.FIXTURES / name / f).read_text("utf-8"))

    def credited(name: str) -> list[str]:
        return sorted(
            c["id"]
            for c in load(name, "highlights.json")["candidates"]
            if ((c.get("signals") or {}).get("events") or {}).get("player_kills")
        )

    for name in ("aircombat_credited", "shooter_uncredited"):
        assert (
            selfcheck.feed_state(load(name, "events.json"), load(name, "highlights.json")) == "read"
        )
    assert credited("aircombat_credited") == ["h001", "h004"]
    assert credited("shooter_uncredited") == []


# -- compare ---------------------------------------------------------------------------------------
def report(verdicts: dict[str, str]) -> dict[str, Any]:
    return {"ollama:m": {"cases": {k: {"verdict": v} for k, v in verdicts.items()}}}


def test_compare_lists_regressions_and_fixes() -> None:
    old = report({"a": "pass", "b": "fail", "c": "pass", "d": "xfail", "gone": "pass"})
    new = report({"a": "flaky", "b": "pass", "c": "pass", "d": "xpass", "new": "fail"})
    assert ce.compare(old, new) == {
        "ollama:m": {"regressed": ["a"], "fixed": ["b"], "new": ["new"], "gone": ["gone"]}
    }
    other = {"claude:x": report({"a": "fail"})["ollama:m"]}
    assert ce.compare(old, other) == {
        "ollama:m -> claude:x": {
            "regressed": ["a"],
            "fixed": [],
            "new": [],
            "gone": ["b", "c", "d", "gone"],
        }
    }


def test_compare_mode_exits_1_on_a_regression(tmp_path: Path, capsys) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(report({"x": "pass"})), "utf-8")
    b.write_text(json.dumps(report({"x": "fail"})), "utf-8")
    assert ce.main(["--compare", str(a), str(b)]) == 1
    assert "regressed: x" in capsys.readouterr().out
    assert ce.main(["--compare", str(a), str(a)]) == 0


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
        "xfail": "planned",
        "expect": {"ops_required": ["fit_to"]},
        "prior": [{"user": "make it short", "reply": "Proposed: shorter"}],
    }
    fake = FakeProvider([reply])
    fake.context_tokens = 50000  # room for the earlier turns next to the transcript
    data = ce.run_all(ce.Runner(fake, ce.Budget(), work), [case])
    assert data["cases"]["t-x"]["verdict"] == "xfail"
    assert data["summary"]["overall"]["runs"] == 0  # xfail cases are not in the pass rate
    assert any(m.get("content") == "make it short" for m in seen[0])


def test_request_cap_stops_the_run(work: Path) -> None:
    fake = FakeProvider([remove_at(2)])
    data = ce.run_all(ce.Runner(fake, ce.Budget(0), work), [CASE])
    run = data["cases"]["t-remove-2"]["runs"][0]
    assert run["status"] == "skipped" and fake.requests == []
    assert data["cases"]["t-remove-2"]["verdict"] == "skipped"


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


# -- the range ops on a fixture: the eval's scalpel and intro cases, replayed without a model -----
REPLAYS = [
    ("sc-cut-range", {"op": "cut_range", "edit_from": 60, "edit_to": 90}),
    ("sc-keep-range", {"op": "keep_range", "edit_from": 120, "edit_to": 180}),
    ("tr-cut-2-min-from-intro", {"op": "cut_range", "edit_from": 0, "edit_to": 120}),
]


@pytest.mark.parametrize(("cid", "op"), REPLAYS, ids=[c for c, _ in REPLAYS])
def test_range_ops_on_continuous_speech_land_in_the_eval_band(
    work: Path, cid: str, op: dict[str, Any]
) -> None:
    """The natural op for the case's prompt (#1367 bench), through ``apply_ops`` with the real
    EdgePlanner on the fixture: the planned length lands in the case's band. The fixture is a
    news panel whose speech runs on for 50 s and more."""
    from cutpoint.assistant import amounts, ops  # noqa: PLC0415
    from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
    from cutpoint.ui.projects import moments_view  # noqa: PLC0415
    from cutpoint.ui.routes.assistant import remap_source  # noqa: PLC0415

    case = next(c for c in ce.load_cases() if c["id"] == cid)
    durations: dict[str, float] = {}
    p = ce.stage_fixture(case["fixture"], work, durations=durations)
    with ce.fixture_stubs(durations):
        hl = json.loads((p / "highlights.json").read_text("utf-8"))
        view = moments_view(hl)["candidates"]
        by_cli = {c["cli_id"]: c for c in view}
        keys = ("id", "source", "start", "end", "label")
        seq = [
            {k: by_cli[i][k] for k in keys}
            for i in ce.sequence_of(case, ce.fixture_meta(case["fixture"]))
        ]
        planner = ai_edges.EdgePlanner(p, remap_source)
        src = seq[0]["source"]
        assert max(e - s for s, e, k in planner.protected(src) if k == "utterance") > 50
        d = ops.Durations({src: hl["sources"][0]["duration"]}, lambda _p: None)
        out = ops.apply_ops(seq, [op], view, d, planner=planner)
        assert out.error is None, out.error
        before = ai_edges.length(seq, planner.plan(seq))
        after = ai_edges.length(out.after, planner.plan(out.after))
    expect = case["expect"]
    if "length_delta" in expect:
        assert ce._in_range(after - before, expect["length_delta"]), (after - before, out)
        asked = op["edit_to"] - op["edit_from"]
        # 2 s of slack: around 60-90 this fixture's speech pass only allows a cut of 27.95 or
        # 31.57 s (it moves every clip start between 92.4 and 96.1 to 91.21 or 94.83)
        assert before - after == pytest.approx(asked, abs=max(2.0, amounts.tolerance(asked)))
        if abs(before - after - asked) > amounts.tolerance(asked):
            assert " s asked" in out.adjustments[0], out.adjustments
    else:
        assert ce._in_range(after, expect["length_after"]), (after, out)
        assert after == pytest.approx(60.0, abs=amounts.tolerance(60.0))
    assert out.adjustments
