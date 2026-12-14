"""#1712: the ``rename`` op gives a clip of the sequence a new label, as the editor's rename does
(trimmed, not empty, at most LABEL_MAX characters of one line). The AI Chat proposes it and
``cutpoint sequence apply`` takes it.

The moments, sources, labels and ops are invented.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import CANDS, SEQ, FakeProvider, call, durations, project, run
from conftest import run_json, write
from cutpoint.assistant import edges, intent, ops, prompting, session, toolcalls
from cutpoint.segments import LABEL_MAX, moment_id


def applied(items: list[Any], before: list[dict[str, Any]] = SEQ) -> ops.Outcome:
    return ops.apply_ops(before, items, list(CANDS), durations())


def test_rename_sets_the_label_and_the_diff_says_relabelled() -> None:
    out = applied([{"op": "rename", "id": "c2", "label": "  the arrival  "}])
    assert out.error is None
    row = next(r for r in out.after or [] if r["id"] == "c2")
    # trimmed, edges and every other field as they were: the editor's rename sets only the label
    assert row == {**SEQ[0], "label": "the arrival"}
    (change,) = [r for r in out.diff if r["changes"]]
    assert change["id"] == "c2" and change["changes"] == ["relabelled"]
    assert (change["before"]["label"], change["after"]["label"]) == ("jump", "the arrival")
    assert ops.change_counts(out.diff) == "1 renamed"  # the user's word; the diff's stays


def test_a_row_not_of_the_analysis_can_be_renamed_too() -> None:
    out = applied([{"op": "rename", "id": "x9", "label": "by hand, renamed"}])
    assert out.error is None and out.after is not None
    assert out.after[2]["label"] == "by hand, renamed"


@pytest.mark.parametrize("label", ["", "   ", None, 3, ["a"]])
def test_an_empty_or_missing_label_is_refused(label: Any) -> None:
    out = applied([{"op": "rename", "id": "c2", "label": label}])
    assert out.after is None and out.error is not None
    assert "op 1 (rename c2)" in out.error and "not empty" in out.error


def test_a_label_up_to_label_max_is_taken_and_a_longer_one_refused() -> None:
    longest = "a" * LABEL_MAX
    out = applied([{"op": "rename", "id": "c2", "label": f" {longest} "}])  # trimmed first
    assert out.error is None and out.after is not None and out.after[0]["label"] == longest
    out = applied([{"op": "rename", "id": "c2", "label": longest + "b"}])
    assert out.error is not None and f"at most {LABEL_MAX} characters" in out.error


@pytest.mark.parametrize("label", ["two\nlines", "a\ttab", "nul\x00", "wide\u2003space"])
def test_a_label_the_editor_refuses_is_refused(label: str) -> None:
    """app.js labelError takes printable text and plain spaces only."""
    out = applied([{"op": "rename", "id": "c2", "label": label}])
    assert out.error is not None and "one line of text" in out.error


def test_a_clip_not_in_the_sequence_or_no_id_is_refused() -> None:
    out = applied([{"op": "rename", "id": "c1", "label": "laugh"}])  # a moment, not in it
    assert out.error is not None and "c1 is not in the sequence" in out.error
    assert "only a clip in the sequence can be renamed" in out.error
    out = applied([{"op": "rename", "label": "laugh"}])
    assert out.error is not None and "id must be a moment id" in out.error


def test_the_same_label_is_no_change() -> None:
    out = applied([{"op": "rename", "id": "c2", "label": " jump "}])
    assert out.error is None and out.after == SEQ
    assert not any(r["changes"] for r in out.diff)
    assert ops.change_counts(out.diff) == "no change"


def test_rename_then_trim_and_remove_in_one_proposal() -> None:
    items = [
        {"op": "rename", "id": "c2", "label": "arrival"},
        {"op": "trim", "id": "c2", "end": 46.0},
        {"op": "rename", "id": "c3", "label": "fall"},
        {"op": "remove", "id": "c3"},
    ]
    out = applied(items)
    assert out.error is None and out.after is not None
    assert [(r["id"], r["label"], r["end"]) for r in out.after] == [
        ("c2", "arrival", 46.0),
        ("x9", "kept by hand", 70.0),
    ]
    changes = {r["id"]: r["changes"] for r in out.diff}
    assert changes == {"c2": ["shortened", "relabelled"], "x9": [], "c3": ["removed"]}


def test_the_tool_schema_lists_rename_with_its_id_and_label() -> None:
    propose = next(t for t in toolcalls.TOOLS if t["function"]["name"] == "propose_edit")
    anyof = propose["function"]["parameters"]["properties"]["ops"]["items"]["anyOf"]
    (schema,) = [s for s in anyof if s["properties"]["op"]["enum"] == ["rename"]]
    assert schema["required"] == ["op", "id", "label"]
    assert "rename" in ops.OPS
    assert any("rename {id, label}" in line for line in toolcalls._JSON_TOOLS)


# -- the AI Chat ---------------------------------------------------------------------------


def proposal(turn: Any) -> dict[str, Any]:
    events = turn.view()["events"]
    assert [e["kind"] for e in events] == ["proposal"], events
    return events[0]


def test_the_chat_proposes_a_rename_alone() -> None:
    ops_ = [{"op": "rename", "id": "m2", "label": "arrival"}]
    fake = FakeProvider([call("propose_edit", summary="Named the jump clip", ops=ops_)])
    prop = proposal(run(fake, "rename the jump clip to arrival"))
    assert prop["ops"] == [{"op": "rename", "id": "c2", "label": "arrival"}]
    assert prop["after"][0]["label"] == "arrival"
    assert [r["changes"] for r in prop["diff"] if r["changes"]] == [["relabelled"]]
    assert prop["length"] == 24.0  # no clip got longer or shorter


def test_the_chat_sends_back_a_rename_to_the_same_label() -> None:
    same = [{"op": "rename", "id": "m2", "label": "jump"}]
    fake = FakeProvider([call("propose_edit", summary="Renamed it", ops=same)])
    turn = run(fake, "rename the jump clip")
    kinds = [e["kind"] for e in turn.view()["events"]]
    assert kinds[0] == "rejected"
    assert "leave the sequence as it is" in turn.view()["events"][0]["text"]


def test_a_rename_with_a_trim_keeps_the_length_asked() -> None:
    """The length checks see only the trim: 24 s less 4 s is the 20 s asked, no send-back."""
    items = [
        {"op": "rename", "id": "m2", "label": "arrival"},
        {"op": "trim", "id": "m2", "end": 46.0},
    ]
    fake = FakeProvider([call("propose_edit", summary="Now 20 s, jump renamed", ops=items)])
    prop = proposal(run(fake, "make it 20 seconds and rename the jump to arrival"))
    assert prop["length"] == 20.0
    row = next(r for r in prop["diff"] if r["id"] == "c2")
    assert row["changes"] == ["shortened", "relabelled"]
    assert prop["after"][0] == {**SEQ[0], "end": 46.0, "label": "arrival", "sticky_end": True}


def test_rename_is_an_edit_word() -> None:
    assert intent.edits("rename the clips")
    assert not intent.edits("what are the clips called?")


@pytest.mark.parametrize(
    ("text", "asks"),
    [
        ("rename the clips", True),
        ("call this one 'arrival'", True),
        ('call clip 3 "the drop"', True),
        ("give the dialogue clips better names", True),
        ("name them after what happens", True),
        ("relabel m3", True),
        ("benenne die Clips um", True),
        ("Clips umbenennen bitte", True),
        ("renomme les clips", True),
        ("renombra los clips", True),
        ("renomeie os clips", True),
        ("hernoem de clips", True),
        ("rinomina le clip", True),
        ("クリップの名前を変えて", True),
        ("don't rename them", False),
        ("call it a day", False),
        ("add the clip named jump", False),
        ("what are the clips called?", False),
        ("a funny name for the dog", False),
        ("sa renommée", False),  # fame
        ("su renombre", False),  # fame
        ("change the clip names", True),
        ("fix the clip names", True),
        ("call clip 3 arrival", True),
        ("call the second clip 'arrival'", True),
        ("give each clip a name", True),
        ("retitle them", True),
        ("label m3 as arrival", True),
        ("cambia los nombres", True),
        ("ändere die Namen", True),
        ("クリップ名を変更して", True),
        ("the new names are fine", False),
        ("keep the new names", False),
        ("I like the new labels", False),
        ("rename my project", False),
        ("name it final.mp4", False),
        ("名前を変えないで", False),
        ("give them a new title card", False),  # on-screen text, not a name
        ("edit the title card", False),
        ("fix the titles on screen", False),
        ("Change the label colours", False),
        ("call clip 3 first", False),  # an order or a time
        ("call m3 at 2 min", False),
    ],
)
def test_a_message_that_asks_to_rename_clips(text: str, asks: bool) -> None:
    assert intent.renames(text) is asks
    read = intent.Intent.from_regex(text)
    assert read.renames is asks and (read.edit or not asks)
    # a reading that left the flag out: the regexes'; else the model's (#1787)
    unread = intent.Intent(edit=True, unread=("rename",))
    assert intent.merge(read, unread).renames is asks
    assert intent.merge(read, intent.Intent(edit=True, renames=True)).renames is True


def rules_sent(text: str, json_mode: bool = False) -> str:
    turn = session.Turn(FakeProvider([]), project(), text)
    return turn._messages(json_mode)[0]["content"]


@pytest.mark.parametrize(
    ("text", "ruled"),
    [
        ("rename the clips", True),
        ("give the clips better names and make it 20 s", True),
        ("benenne die Clips um", True),
        ("make it 20 s", False),
        ("x", False),
        ("fix the washed-out colours", False),
        ("should I rename the clips?", False),  # advice: no rule
        ("what would be good names for the clips?", False),
        ("could you give the clips better names?", True),  # a polite ask, no advice
        ("can you name them after what happens?", True),
        ("kannst du die Clips umbenennen?", True),
        ("peux-tu renommer les clips ?", True),
        ("¿puedes renombrar los clips?", True),
        ("クリップの名前を変えてくれる\uff1f", True),  # full-width question mark
    ],
)
def test_the_name_rule_is_sent_only_on_a_rename_turn(text: str, ruled: bool) -> None:
    for json_mode in (False, True):
        sent = rules_sent(text, json_mode)
        assert (prompting.RENAME_RULE in sent) is ruled, (text, json_mode)
    assert prompting.RENAME_RULE not in prompting.__dict__.get("RULES", "")
    assert "transcript, label and events" in prompting.RENAME_RULE
    assert "user's language" in prompting.RENAME_RULE


# -- what the summary claims --------------------------------------------------------------


@pytest.mark.parametrize(
    "summary",
    [
        "Renamed the jump clip",
        "Gave them new names; renaming done",
        "Relabelled m2",
        "Named the clips",
    ],
)
def test_a_summary_that_claims_a_rename_needs_one(summary: str) -> None:
    trim = applied([{"op": "trim", "id": "c2", "end": 46.0}])
    gap = ops.summary_gap(summary, trim.diff)
    assert gap is not None and "renamed" in gap
    named = applied([{"op": "rename", "id": "c2", "label": "arrival"}])
    assert ops.summary_gap(summary, named.diff) is None


@pytest.mark.parametrize(
    "summary",
    [
        "Trimmed the clip named arrival",
        "Trimmed the clip named m2",
        "Kept the clip named it",
        "Moved the one named the moments",
        "Moved the jump first",
        "Shortened the names list",
    ],
)
def test_a_summary_that_only_mentions_a_name_claims_no_rename(summary: str) -> None:
    out = applied([{"op": "trim", "id": "c2", "end": 46.0}, {"op": "move", "id": "c3", "to": 1}])
    gap = ops.summary_gap(summary, out.diff)
    assert gap is None or "renamed" not in gap


def test_the_chat_shows_a_claimed_rename_it_does_not_make_with_the_real_changes() -> None:
    """As for any other false claim (#1478): no send-back, the ops' changes next to it."""
    trim = [{"op": "trim", "id": "m2", "end": 46.0}]
    fake = FakeProvider([call("propose_edit", summary="Renamed and trimmed the jump", ops=trim)])
    prop = proposal(run(fake, "trim the jump to 46 s and rename it to arrival"))
    assert prop["summary"].endswith("(Changes: 1 shortened; 20 s in all.)")
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Renamed the jump",
                ops=[{"op": "rename", "id": "m2", "label": "arrival"}],
            )
        ]
    )
    assert proposal(run(fake, "rename the jump to arrival"))["summary"] == "Renamed the jump"


# -- the "cut exactly" suggestion -------------------------------------------------------------


def test_the_cut_exactly_suggestion_keeps_the_renames() -> None:
    def reply(messages: list[dict[str, Any]]) -> Any:
        text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
        sids = [re.search(rf'"pos":\s*{n},\s*"id":\s*"(m\d+)"', text)[1] for n in (1, 3)]
        items = [{"op": "trim", "id": sid, "end_delta": -3} for sid in sids]
        items.append({"op": "rename", "id": sids[0], "label": "arrival"})
        return call("propose_edit", summary="Trimmed and renamed", ops=items)

    turn = run(FakeProvider([reply]), "trim 6 s and rename the jump to arrival")
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal", turn.view()["events"]
    (own,) = event["suggestions"]
    assert own["ops"] == [
        {"op": "rename", "id": "c2", "label": "arrival"},
        {"op": "shorten", "seconds": 6.0},
    ]
    assert own["after"][0]["label"] == "arrival"
    assert own["length"] == pytest.approx(18.0)


# -- cutpoint sequence apply --------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_media(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable(path):
        raise OSError(f"no media in tests: {path}")

    monkeypatch.setattr(edges, "probe", unreadable)


@pytest.fixture
def cli_project(home: Path, tmp_path: Path) -> Path:
    a = str(write(tmp_path / "v" / "a.mp4"))
    p = home / "projects" / "p"
    hl = {
        "sources": [{"path": a, "duration": 100.0}],
        "candidates": [
            {"id": "h001", "source": a, "start": 10.0, "end": 20.0, "score": 90, "label": "one"},
            {"id": "h002", "source": a, "start": 40.0, "end": 50.0, "score": 70, "label": "two"},
        ],
    }
    write(p / "highlights.json", json.dumps(hl))
    rows = [
        {"id": moment_id(a, s, e), "source": a, "start": s, "end": e, "label": lb}
        for s, e, lb in ((10.0, 20.0, "one"), (40.0, 50.0, "two"))
    ]
    write(p / "ui" / "review.json", json.dumps({"segments": rows, "updated": "x"}))
    return p


def test_sequence_apply_renames_a_clip(cli_project: Path, tmp_path: Path, capsys) -> None:
    items = [{"op": "rename", "id": "h002", "label": " the  landing "}]
    path = str(write(tmp_path / "ops.json", json.dumps(items)))
    code, doc = run_json(capsys, ["sequence", "apply", "p", path])
    assert code == 0 and doc["ok"], doc
    assert doc["outputs"]["line"] == "1 renamed; 20.0 s -> 20.0 s"
    saved = json.loads((cli_project / "ui" / "review.json").read_text(encoding="utf-8"))
    assert [s["label"] for s in saved["segments"]] == ["one", "the  landing"]
    assert [(s["start"], s["end"]) for s in saved["segments"]] == [(10.0, 20.0), (40.0, 50.0)]


def test_sequence_apply_refuses_an_empty_rename_and_writes_nothing(
    cli_project: Path, tmp_path: Path, capsys
) -> None:
    before = (cli_project / "ui" / "review.json").read_text(encoding="utf-8")
    path = str(write(tmp_path / "ops.json", json.dumps([{"op": "rename", "id": "h001"}])))
    code, doc = run_json(capsys, ["sequence", "apply", "p", path])
    assert code == 1 and doc["error"]["code"] == "bad_args"
    assert "not empty" in doc["error"]["message"]
    assert (cli_project / "ui" / "review.json").read_text(encoding="utf-8") == before


def test_the_cut_exactly_suggestion_drops_a_rename_of_a_clip_it_does_not_add() -> None:
    """The suggestion keeps no add, so a rename of the added clip would make it fail."""

    def reply(messages: list[dict[str, Any]]) -> Any:
        text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
        sids = [re.search(rf'"pos":\s*{n},\s*"id":\s*"(m\d+)"', text)[1] for n in (1, 3)]
        items: list[dict[str, Any]] = [{"op": "add", "id": "m1"}]
        items += [{"op": "trim", "id": sid, "end_delta": -3} for sid in sids]
        items.append({"op": "rename", "id": "m1", "label": "the laugh"})
        items.append({"op": "rename", "id": sids[0], "label": "arrival"})
        return call("propose_edit", summary="Trimmed, added and renamed", ops=items)

    turn = run(FakeProvider([reply]), "trim 6 s and rename the jump to arrival")
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal", turn.view()["events"]
    (own,) = event["suggestions"]
    assert own["ops"] == [
        {"op": "rename", "id": "c2", "label": "arrival"},
        {"op": "shorten", "seconds": 6.0},
    ]
