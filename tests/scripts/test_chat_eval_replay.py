"""Model-free gate over ``scripts/chat_eval.py``: each chat_eval case with a clear ideal op is
replayed through the real AI Chat turn routes with a scripted provider (no model, no network),
and the case's own checks decide. ``tests/fixtures/chat_eval/ideal_ops.json`` holds the ideal ops
(several alternative lists per case: it passes when every one passes), the alternatives that fail
today for a known code reason (``xfail``, with the issue, and the ``fails`` checks) and the cases
left out, each with its reason. An alternative may carry an ``answer`` string, sent with the ops.

The intent reader is off: this gates code paths after the reading, not the schema reader
(a test that needs the model's reading scripts it).

The gate catches code regressions (a case that passed stops passing) and flips a known failure
to XPASS when a fix lands: strict xfail then fails the run, so the entry is removed with the fix.
A known failure counts only when it fails the checks the entry names; any other failure is a
regression and fails the test.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import FakeProvider, call
from conftest import load_script, set_config
from cutpoint.assistant import context, intent_reader, providers
from cutpoint.assistant.providers import Reply
from cutpoint.moments import moments_view
from cutpoint.state import reset_state

pytestmark = pytest.mark.script
ce = load_script("chat_eval")

IDEAL = json.loads((ce.FIXTURES / "ideal_ops.json").read_text("utf-8"))
CASES = {c["id"]: c for c in ce.load_cases()}


class KnownFailure(Exception):
    """An xfail alternative failed only the checks its entry names."""


TOTAL = re.compile(r'"total":\{"clips":\d+,"len":([\d.]+)\}')
SECONDS = re.compile(r"^@total(?:([+-])(\d+(?:\.\d+)?))?$")


def _request_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))


def _alternatives(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The alternatives of a case as dicts: ``ops`` and, when it fails today, ``xfail``."""
    return [a if isinstance(a, dict) else {"ops": a} for a in spec["alternatives"]]


def _resolve(
    ops: list[dict[str, Any]], messages: list[dict[str, Any]], short: Any
) -> list[dict[str, Any]]:
    """``ops`` as the model would send them: cli ids (h001) as the short ids it was shown, and
    ``@total[+-N]`` as seconds of the sequence length stated in the request."""
    out = copy.deepcopy(ops)
    for op in out:
        if isinstance(op.get("id"), str) and op["id"].startswith("h"):
            op["id"] = short(op["id"])
        if isinstance(op.get("ids"), list):
            op["ids"] = [short(i) if str(i).startswith("h") else i for i in op["ids"]]
        for key, value in op.items():
            found = SECONDS.match(value) if isinstance(value, str) else None
            if found:
                row = TOTAL.search(_request_text(messages))
                assert row, "no total row in the request"
                total = float(row.group(1))
                delta = float(found.group(2) or 0) * (-1 if found.group(1) == "-" else 1)
                op[key] = round(total + delta, 1)
    return out


def _dropped(
    ideal: list[dict[str, Any]], delivered: list[Any], proposal: dict[str, Any]
) -> str | None:
    """What of the ideal ops the applied proposal lacks: code's own proposal must not hide it.
    ``ideal`` is the case's alternative (cli ids, as the proposal reports them) and ``delivered``
    the ops of each propose_edit call that reached the turn."""
    if not delivered:
        return "the scripted propose_edit never reached the turn"
    ops = [o for o in proposal.get("ops") or [] if isinstance(o, dict)]
    kinds = sorted({str(o.get("op")) for o in ideal} - {o.get("op") for o in ops})
    if kinds:
        return f"ideal op kind dropped from the proposal: {kinds}"
    have = {(o.get("op"), o["id"]) for o in ops if isinstance(o.get("id"), str)}
    pairs = sorted(
        f"{o['op']} {o['id']}"
        for o in ideal
        if isinstance(o.get("id"), str) and (o.get("op"), o["id"]) not in have
    )
    return f"ideal ops dropped from the proposal: {pairs}" if pairs else None


_REPLAYED: dict[str, list[dict[str, Any]]] = {}
_FAILED: list[str] = []  # the replay's own failure, shown by every test instead of replaying again


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    w = tmp_path / "work"
    monkeypatch.setenv("CUTPOINT_PROJECTS_DIR", str(w / "projects"))
    monkeypatch.setenv("CUTPOINT_CACHE_DIR", str(w / "cache"))
    reset_state()
    return w


@pytest.fixture
def replayed(
    work: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, list[dict[str, Any]]]:
    """Every case of the ideal-ops file played once per alternative, in one app session:
    ``{case id: [turn outcome, ...]}``. The first test to ask plays them (with its own isolated
    home and project folder); the others read the result."""
    if _FAILED:
        pytest.fail(_FAILED[0])
    if _REPLAYED:
        return _REPLAYED
    results: dict[str, list[dict[str, Any]]] = {}
    fake = FakeProvider([])
    fake.local = False  # a hosted model never sees the project folder
    key = providers.consent_key(fake)  # pyright: ignore[reportArgumentType]
    set_config(home, assistant={"consent": [key], "read_intent": False})
    tables: list[Any] = []  # the moment table of each turn: its short ids are what the model sees
    real_init = context.MomentTable.__init__

    def spy(self: Any, *a: Any, **k: Any) -> None:
        real_init(self, *a, **k)
        tables.append(self)

    monkeypatch.setattr(context.MomentTable, "__init__", spy)
    runner = ce.Runner(fake, ce.Budget(), work)
    try:
        with runner.session():
            for cid, spec in IDEAL["cases"].items():
                case = CASES[cid]
                project = runner.project(case["fixture"])
                assert project is not None
                hl = json.loads((project / "highlights.json").read_text("utf-8"))
                view = moments_view(hl) or {"candidates": []}
                real = {c["cli_id"]: c["id"] for c in view["candidates"]}

                def short(cli: str, real: dict[str, str] = real) -> str:
                    return tables[-1].name(real[cli])

                results[cid] = []
                for alt in _alternatives(spec):

                    def step(
                        messages: list[dict[str, Any]],
                        ops: list = alt["ops"],
                        answer: str | None = alt.get("answer"),
                        short: Any = short,
                    ):
                        resolved = _resolve(ops, messages, short)
                        extra = {"answer": answer} if answer else {}
                        return call(
                            "propose_edit", summary="Replay of the ideal op", ops=resolved, **extra
                        )

                    fake.script = [step] * 4  # a rejected proposal is sent back, and sent again
                    seen = len(tables)
                    out = runner.run_case(case)
                    assert len(tables) > seen, f"{cid}: no turn was built"
                    out["checks"] = ce.evaluate(case["expect"], out)
                    # the ideal op must be accepted as sent: no OpsError, no send-back and a
                    # proposal applied (not only the case's checks passing)
                    sent_back = [
                        e.get("text") for e in out.get("events", []) if e.get("kind") == "rejected"
                    ]
                    refused = (
                        f"turn {out['status']}: {out.get('error')}"
                        if out.get("status") != "done" or out.get("error")
                        else f"ideal op sent back: {sent_back[0]}"
                        if sent_back
                        else "no proposal applied"
                        if not out.get("proposal") or out.get("after") is None
                        else _dropped(alt["ops"], list(runner.budget.sent), out["proposal"])
                    )
                    out["checks"]["replayed"] = refused
                    results[cid].append(out)
    except Exception as e:  # noqa: BLE001
        _FAILED.append(f"the replay raised {type(e).__name__}: {e}")
        pytest.fail(_FAILED[0])
    _REPLAYED.update(results)
    return _REPLAYED


def _failed(out: dict[str, Any]) -> dict[str, str]:
    return {k: v for k, v in out["checks"].items() if v}


def _params() -> list[Any]:
    """One test per case (every alternative that is not a known failure must pass) and one per
    alternative that fails today for a known code reason."""
    out = []
    for cid, spec in IDEAL["cases"].items():
        alts = _alternatives(spec)
        if any("xfail" not in a for a in alts):
            out.append(pytest.param(cid, None, id=cid))
        for n, alt in enumerate(alts):
            if "xfail" in alt:
                # strict: a known open bug flips to XPASS when its fix lands, and the strict
                # failure says to drop the entry. Only a KnownFailure (the checks named in the
                # entry's "fails") is an expected failure; any other failure is a regression.
                mark = pytest.mark.xfail(reason=alt["xfail"], raises=KnownFailure, strict=True)
                out.append(pytest.param(cid, n, marks=mark, id=f"{cid}[{n + 1}]"))
    return out


@pytest.mark.slow
@pytest.mark.parametrize(("cid", "only"), _params())
def test_ideal_op_passes_the_case_checks(
    replayed: dict[str, list[dict[str, Any]]], cid: str, only: int | None
) -> None:
    alts = _alternatives(IDEAL["cases"][cid])
    runs = [
        (n, out)
        for n, out in enumerate(replayed[cid])
        if (n == only if only is not None else "xfail" not in alts[n])
    ]
    failed = [(n, _failed(out)) for n, out in runs if _failed(out)]
    if not failed:
        return
    why = "; ".join(
        f"alternative {n + 1}: " + ", ".join(f"{k}: {v}" for k, v in f.items()) for n, f in failed
    )
    if only is not None and set(failed[0][1]) <= set(alts[only]["fails"]):
        raise KnownFailure(why)
    pytest.fail(why)


@pytest.mark.slow
def test_the_snap_moves_mid_sentence_cuts_of_its_fixture(
    replayed: dict[str, list[dict[str, Any]]],
) -> None:
    """The mid_sentence sequence of news_commentary gives the snap something to move: as
    planned before, cuts land mid-sentence and inside words; after code applies the ideal snap
    through the bench's own path, every exported cut lands at a sentence end."""
    [out] = replayed["sc-snap-mid-sentence"]
    assert [o["op"] for o in out["proposal"]["ops"]] == ["snap"]
    before = {**out, "after": None}
    assert ce.check_ends_at_sentence(True, before) is not None
    assert ce.check_no_mid_word(True, before) is not None
    assert ce.check_ends_at_sentence(True, out) is None
    assert ce.check_no_mid_word(True, out) is None
    moved = {
        (r["id"], n): (was, now)
        for r in out["after"]
        for n, (was, now) in enumerate(
            zip(out["before_edges"][r["id"]], out["after_edges"][r["id"]], strict=True)
        )
        if was != now
    }
    # three ends (h008, h002, h001) and one start (h002, mid-sentence after "were,")
    assert sorted(moved) == [("h001", 1), ("h002", 0), ("h002", 1), ("h008", 1)], moved


# (case, what the scripted model does: its ops, or the text of a reply alone, the checks that fail)
SNAP_BEHAVIOURS = [
    ("sc-snap-to-speech", "I can't help with that here.", {"reply_match"}),
    (
        "sc-snap-to-speech",
        [{"op": "trim", "id": "h002", "end_delta": -1.5}],
        {"outcome", "ops_forbidden", "reply_match"},
    ),
    ("sc-snap-to-speech", [{"op": "remove", "id": "h002"}], {"outcome", "reply_match"}),
    ("sc-snap-to-speech", [{"op": "snap"}], set()),
    # a snap beside a trim is sent back every time: the turn fails, whatever its line quotes
    (
        "sc-snap-to-speech",
        [{"op": "snap"}, {"op": "trim", "id": "h002", "end_delta": -1.5}],
        {"reply_match", "reply_forbid"},
    ),
    # the model's own words, true or not, are not the tool's result
    ("sc-snap-to-speech", "The cuts already land at sentence ends.", {"reply_match"}),
    ("sc-snap-to-speech", "I already told you I can't do that.", {"reply_match"}),
    ("sc-snap-no-speech", [{"op": "snap"}], set()),
    # the mid_sentence sequence has a start mid-sentence too (h002's)
    ("sc-snap-mid-sentence", [{"op": "snap"}], set()),
    # the chat drops a model's edges (#2173): a snap of the ends alone is the plain snap there
    ("sc-snap-mid-sentence", [{"op": "snap", "edges": "end"}], set()),
    ("sc-de-snap-sentence", [{"op": "snap", "edges": "end"}], set()),
    # a mix on an empty sequence needs three moments added; a reply alone adds none
    (
        "mx-podcast-funny-mix",
        [{"op": "add", "id": "h001"}, {"op": "add", "id": "h002"}, {"op": "add", "id": "h003"}],
        set(),
    ),
    ("mx-podcast-funny-mix", "Here is a ranking of the funny bits.", {"outcome", "added_count"}),
    # a snap that leaves h002 (its start and end mid-sentence) as it is fails
    (
        "sc-snap-mid-sentence",
        [{"op": "snap", "ids": ["h003", "h008", "h001", "h007"]}],
        {"ends_at_sentence"},
    ),
    # the words are at 46.82-48.22 s of h003, which the reordered edit plays at 101.75-103.15 s:
    # a cut sent in the hit's source seconds is moved there by code (repair_cut_source), so it
    # passes (cut_range_at 101.75 within 5 s, 1.4 s cut); a cut of other seconds still fails
    (
        "sc-cut-where-said-later-row",
        [{"op": "cut_range", "edit_from": 46.82, "edit_to": 48.22}],
        set(),
    ),
    (
        "sc-cut-where-said-later-row",
        [{"op": "cut_range", "edit_from": 10.0, "edit_to": 12.0}],
        {"cut_range_at"},
    ),
    (
        "sc-cut-where-said-later-row",
        "Nothing to cut.",
        {"outcome", "ops_required", "cut_range_at", "length_delta"},
    ),
    # a clock in the message: the late rules name the row playing then; moving it to the start
    # passes; removing the first clip (h008 then plays first, but a clip is gone) or doing
    # nothing fails
    ("in-start-with-2-15", [{"op": "move", "id": "h008", "to": 1}], set()),
    ("in-start-with-2-15", [{"op": "remove", "id": "h003"}], {"removed_count"}),
    ("in-start-with-2-15", "That time is in the second clip.", {"outcome", "first"}),
]
# the cases whose scripted model searches the words said first (find_words of what the message
# quotes after "says"), as their tools_required asks
SEARCHES_FIRST = {"sc-cut-where-said-later-row"}


@pytest.mark.slow
def test_the_snap_cases_score_each_behaviour(
    work: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The snap cases with nothing to move, played through the bench's own path: only the snap
    passes. A text reply alone fails, even one that says the cuts are fine (a guess without the
    tool), and so do a trim, a removal and a snap beside a trim (sent back until the turn
    fails). Code's line of why is a reply, so ``reply_match`` reads it (no check of the muted
    lines is needed). On the mid_sentence sequence a snap that leaves its mid-sentence start
    fails; the plain snap passes, and so does one with edges "end", which the chat drops."""
    _scored(work, home, monkeypatch, SNAP_BEHAVIOURS)


# (case, the scripted model's ops, the checks that fail)
SHORTEN_BEHAVIOURS = [
    ("tk-news-shorten-first", [{"op": "shorten", "to": 30, "ids": ["h003"]}], set()),
    # "to about 30 seconds" given as 30 s off: code makes it the clip's length
    ("tk-news-shorten-first", [{"op": "shorten", "seconds": 30, "ids": ["h003"]}], set()),
    # "by 2 seconds" is no clip's length: the model's shorten stands
    ("sc-shorten-every-clip", [{"op": "shorten", "seconds": 2, "from": "each"}], set()),
    ("sc-shorten-every-clip", [{"op": "shorten", "to": 2}], {"length_delta"}),
]


@pytest.mark.slow
def test_a_shorten_to_a_clip_length_scores_as_asked(
    work: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shorten the model gives as the seconds off for "the first clip to about 30 seconds"
    passes once code makes it the length both readers read (the bench runs with the reader,
    which read a clip length of 30 s in every recorded run); a shorten of "every clip by 2
    seconds" is left as the model gave it (a ``to`` of 2 s there takes far too much and fails)."""
    readings = {"tk-news-shorten-first": {"clip_seconds": 30}, "sc-shorten-every-clip": {}}
    _scored(work, home, monkeypatch, SHORTEN_BEHAVIOURS, readings)


def _scored(
    work: Path,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    behaviours: list[Any],
    readings: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Each of ``behaviours`` (case, ops or a reply's text, the checks that fail) played
    through the bench's own path with a scripted model: the checks that fail are those named.
    ``readings``: the intent reader is on, its model reading a case's fields (the rest empty)."""
    fake = FakeProvider([])
    fake.local = False
    key = providers.consent_key(fake)  # pyright: ignore[reportArgumentType]
    set_config(home, assistant={"consent": [key], "read_intent": False})
    if readings is not None:  # the suite turns the reader off (conftest)
        monkeypatch.setattr(intent_reader, "reader_for", intent_reader.IntentReader)
    tables: list[Any] = []
    real_init = context.MomentTable.__init__

    def spy(self: Any, *a: Any, **k: Any) -> None:
        real_init(self, *a, **k)
        tables.append(self)

    monkeypatch.setattr(context.MomentTable, "__init__", spy)
    runner = ce.Runner(fake, ce.Budget(), work)
    got = []
    with runner.session():
        for cid, ops, _fails in behaviours:
            case = CASES[cid]
            project = runner.project(case["fixture"])
            assert project is not None
            view = moments_view(json.loads((project / "highlights.json").read_text("utf-8")))
            real = {c["cli_id"]: c["id"] for c in (view or {"candidates": []})["candidates"]}
            read = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, "edit": True}
            read |= (readings or {}).get(cid, {})

            def step(
                messages: list[dict[str, Any]], ops: Any = ops, real: Any = real, read: Any = read
            ):
                if messages[0]["content"].startswith(intent_reader.PROMPT):
                    return Reply(json.dumps(read), [], {})
                if isinstance(ops, str):
                    return Reply(ops, [], {"role": "assistant"})
                resolved = _resolve(ops, messages, lambda cli: tables[-1].name(real[cli]))
                return call("propose_edit", summary="Done", ops=resolved)

            search = (
                [call("find_words", query=case["message"].split("says ", 1)[1])]
                if cid in SEARCHES_FIRST
                else []
            )
            fake.script = [*search, *[step] * 4]
            out = runner.run_case(case)
            got.append({k for k, v in ce.evaluate(case["expect"], out).items() if v})
    for (cid, ops, fails), failed in zip(behaviours, got, strict=True):
        assert failed == fails, (cid, ops, failed)


# (what the answer round says, the checks that fail): the model proposes the move twice with no
# answer, so the chat asks once more for the answer alone
ANSWER_ROUNDS = [
    ("Yes, the sock roast is in your sequence, at position 6.", set()),
    ("No, the sock roast isn't in this sequence.", {"reply_match", "reply_forbid"}),
    ("", {"reply_match"}),
]


@pytest.mark.slow
def test_the_answer_round_is_what_a_question_case_reads(
    work: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``qa-is-it-there-and-move`` with a model that proposes the move and never answers: the
    answer round's sentence is the reply ``reply_match`` and ``reply_forbid`` read, and its request
    is counted (3: the proposal, the send-back, the answer round). A wrong "no" and no answer fail."""
    fake = FakeProvider([])
    fake.local = False
    key = providers.consent_key(fake)  # pyright: ignore[reportArgumentType]
    set_config(home, assistant={"consent": [key], "read_intent": False})
    tables: list[Any] = []
    real_init = context.MomentTable.__init__

    def spy(self: Any, *a: Any, **k: Any) -> None:
        real_init(self, *a, **k)
        tables.append(self)

    monkeypatch.setattr(context.MomentTable, "__init__", spy)
    runner = ce.Runner(fake, ce.Budget(), work)
    case = CASES["qa-is-it-there-and-move"]
    with runner.session():
        project = runner.project(case["fixture"])
        assert project is not None
        view = moments_view(json.loads((project / "highlights.json").read_text("utf-8")))
        real = {c["cli_id"]: c["id"] for c in (view or {"candidates": []})["candidates"]}

        def propose(messages: list[dict[str, Any]]) -> Reply:
            ops = [{"op": "move", "id": "h015", "to": 0}]
            resolved = _resolve(ops, messages, lambda cli: tables[-1].name(real[cli]))
            return call("propose_edit", summary="Move the sock roast to the start.", ops=resolved)

        for said, fails in ANSWER_ROUNDS:
            asked = Reply(said, [], {"role": "assistant", "content": said})
            fake.script = [propose, propose, asked]
            out = runner.run_case(case)
            assert out["requests"] == 3, said
            failed = {k for k, v in ce.evaluate(case["expect"], out).items() if v}
            assert failed == fails, (said, failed)


def test_every_case_is_replayed_or_left_out_with_a_reason() -> None:
    cases, excluded = set(IDEAL["cases"]), set(IDEAL["excluded"])
    assert not cases & excluded
    assert set(CASES) == cases | excluded, "add a new case to ideal_ops.json (cases or excluded)"
    assert all(IDEAL["excluded"].values())
    for cid, spec in IDEAL["cases"].items():
        assert spec["alternatives"], cid
        for alt in _alternatives(spec):
            if "xfail" in alt:
                assert re.match(r"#\d+", alt["xfail"]), f"{cid}: cite the issue"
                assert alt.get("fails"), f"{cid}: name the checks it fails"
