"""What analysis saw, for the assistant (#634): find_moments searches the vision labels and the
events VLM windows, a moment's row carries its cues, and a generic label gives way to what the
vision model saw, in AI Chat and in the ``cutpoint ui`` moments list."""

from __future__ import annotations

import json

from assistant_helpers import FakeProvider, call, durations
from cutpoint.assistant import context, session
from cutpoint.moments import moments_view

A, B = "/v/a.mp4", "/v/b.mp4"
SKI = {  # an action-cam candidate's signals: the grids' maximum over the clip, 0-1
    "airtime": 0.0,
    "crash": 0.0,
    "vlm": 0.4,
    "speed": 0.62,
    "social": 0.0,
    "carve": 0.71,
    "scenic": 0.1,
    "speech": 0.0,
    "faces": 0.0,
    "stopped": 0.0,
    "short_clip": 0.0,
    "beauty": 0.33,
    "people": 0.05,
    "group": 0.0,
    "voice_laughter": 0.0,
    "voice": 0.2,
    "wipeout": 0.0,
    "keywords": [],
    "vision": None,
}
CANDS = [
    {"id": "c1", "source": A, "start": 10.0, "end": 20.0, "score": 90, "label": "big laugh",
     "transcript": "haha no way", "signals": {"events": {"laughter": 0.3, "scream": 0.0}}},
    {"id": "c2", "source": A, "start": 40.0, "end": 50.0, "score": 70, "label": "action-moment",
     "vision_label": "smooth skiing run", "signals": {"vision": 6.4}},
    {"id": "c3", "source": B, "start": 5.0, "end": 12.0, "score": 60, "label": "carve",
     "kind": "carve", "signals": SKI},
    {"id": "c4", "source": B, "start": 30.0, "end": 38.0, "score": 50, "label": "action-moment",
     "signals": {"events": {"vlm": {"label": "transit-ride", "highlight": 2}}}},
    {"id": "v001", "source": B, "start": 60.0, "end": 66.0, "score": 40, "label": "view",
     "pool": "visual", "kind": "view", "signals": {**SKI, "beauty": 0.9, "stopped": 1.0}},
]  # fmt: skip
EVENTS = {
    "windows": [
        {"source": B, "start": 4.0, "end": 14.0, "label": "fast-groomer",
         "summary": "Rider carves down a wide groomed run past snowy pines.",
         "highlight_score": 6, "funny_score": 1,
         "tags": {"fast_open": 8, "trees": 5, "jump_air": 0},
         "events": [{"t": 8.0, "what": "spray off a hard turn", "funny": 0, "hype": 6}]},
        {"source": B, "start": 58.0, "end": 70.0, "label": "lift-view",
         "summary": "Wide view of the valley from a stop at the top.",
         "highlight_score": 7, "funny_score": 0, "tags": {"scenic_vista": 9}},
        {"source": A, "start": 4.0, "end": 14.0, "summary": 3},  # not text: left out
        {"source": B, "start": 9.0, "end": 9.0},  # empty: dropped
        "junk",
    ]
}  # fmt: skip


def table(segments=()) -> context.MomentTable:
    return context.MomentTable(list(CANDS), list(segments), context.vlm_windows(EVENTS))


def test_vlm_windows_keeps_checked_fields_only() -> None:
    wins = context.vlm_windows(EVENTS)
    assert [(w["source"], w["start"]) for w in wins] == [(B, 4.0), (B, 58.0), (A, 4.0)]
    assert wins[0]["label"] == "fast groomer" and wins[0]["what"] == ["spray off a hard turn"]
    assert wins[0]["tags"]["fast_open"] == 8 and wins[0]["tags"]["transit"] == 0
    assert wins[2]["summary"] == "" and wins[2]["label"] == ""
    assert context.vlm_windows(None) == [] and context.vlm_windows({"windows": "x"}) == []


def test_find_moments_matches_vision_labels_vlm_text_and_tags() -> None:
    t = table()
    assert t.find("smooth skiing") == ["c2"]  # vision_label
    assert t.find("pines") == ["c3"]  # window summary
    assert t.find("spray") == ["c3"]  # a moment the window named
    assert t.find("transit") == ["c4"]  # the VLM window label in signals.events
    assert t.find("valley") == ["v001"]
    assert t.find("laughter") == ["c1"]  # heard


def test_find_moments_matches_strong_cues_by_name_strongest_first() -> None:
    t = table()
    # beauty 9 (v001) is found; beauty 3 (c3) is too weak to count
    assert t.find("beauty shots") == ["v001"]
    assert t.find("scenic") == ["v001"]  # scenic_vista 9 (c3's scenic is 1)
    assert t.find("carve") == ["c3", "v001"]  # carve 7 both; c3 also has it as label and kind
    # equal word counts: the stronger cue the word names goes first, whatever the rank
    hi = {**CANDS[2], "id": "w2", "signals": {**SKI, "speed": 0.95}}
    lo = {**CANDS[2], "id": "w1", "signals": {**SKI, "speed": 0.55}}
    assert context.MomentTable([lo, hi], []).find("speed") == ["w2", "w1"]


def test_find_moments_commentary_only_breaks_ties() -> None:
    def view(cid: str, beauty: float, said: str = "") -> dict:
        return {"id": cid, "source": B, "start": 1.0, "end": 7.0, "score": 40, "label": "view",
                "kind": "view", "pool": "visual", "transcript": said,
                "signals": {**SKI, "beauty": beauty}}  # fmt: skip

    quiet, talky = view("q", 0.9), view("t", 0.9, "look at that")
    assert context.MomentTable([quiet, talky], []).find("beauty") == ["t", "q"]
    # no transcript on either: the rank, as before
    plain = view("t", 0.9)
    assert context.MomentTable([quiet, plain], []).find("beauty") == ["q", "t"]
    # a stronger cue without commentary still goes first
    strong = view("s", 0.95)
    assert context.MomentTable([talky, strong], []).find("beauty")[0] == "s"


def test_find_moments_commentary_does_not_beat_a_clearly_higher_score() -> None:
    def cand(cid: str, score: float, said: str = "", pool: str = "visual") -> dict:
        c = {"id": cid, "source": B, "start": 1.0, "end": 7.0, "score": score, "label": "view",
             "kind": "view", "transcript": said}  # fmt: skip
        return {**c, "pool": pool} if pool else c

    quiet, talky = cand("v001", 9.0), cand("v002", 5.1, "wow")
    assert context.MomentTable([quiet, talky], []).find("view") == ["v001", "v002"]
    funny_hi, funny_lo = cand("h001", 90, "", ""), cand("h002", 20, "ha", "")
    assert context.MomentTable([funny_hi, funny_lo], []).find("view") == ["h001", "h002"]
    # a real tie (same pool, same shown score): commentary goes first
    tie_q, tie_t = cand("v003", 5.1), cand("v004", 5.12, "wow")
    assert context.MomentTable([tie_q, tie_t], []).find("view") == ["v004", "v003"]


def test_find_moments_survives_a_score_that_is_not_a_number() -> None:
    def cand(cid: str, score: object) -> dict:
        return {"id": cid, "source": B, "start": 1.0, "end": 7.0, "score": score, "label": "view",
                "kind": "view", "pool": "visual"}  # fmt: skip

    good = [cand("v001", 9.0), cand("v002", 5.0)]
    expect = context.MomentTable(good, []).find("view")
    for bad in ("high", None, True):
        got = context.MomentTable([*good, cand("v003", bad)], []).find("view")
        assert [r for r in got if r != "v003"] == expect


def test_a_cue_word_matches_parts_of_cue_names_by_prefix() -> None:
    """#634 F1: "air" names airtime and jump_air, not transit, so a ride between runs never
    outranks a jump for "big air"."""
    lift = {"id": "lift", "source": A, "start": 0.0, "end": 8.0, "score": 90, "label": "ride"}
    jump = {**lift, "id": "jump", "start": 20.0, "end": 28.0, "score": 50, "label": "send"}
    wins = context.vlm_windows(
        {
            "windows": [
                {"source": A, "start": 0.0, "end": 8.0, "tags": {"transit": 9}},
                {"source": A, "start": 20.0, "end": 28.0, "tags": {"jump_air": 8}},
            ]
        }
    )
    t = context.MomentTable([lift, jump], [], wins)
    assert t.find("big air") == ["jump"]
    assert t.find("transit") == ["lift"]
    assert t.find("tran") == ["lift"]
    assert t.find("lift") == ["lift"]
    assert t.find("shuttle") == ["lift"]  # a generic word of the cue (#1478)
    assert t.find("gondola") == [] and t.find("chair") == []  # no sport's own word
    assert not context._names("air", "transit")
    assert not context._names("side", "indoor_break") and not context._names("hair", "transit")
    assert context._names("crash", "crash_fall") and not context._names("air", "transit")


def funny_table() -> context.MomentTable:
    base = {"source": A, "score": 50, "label": "ride"}
    cands = [
        {**base, "id": "fun", "start": 0.0, "end": 8.0},  # the VLM window's funny score
        {**base, "id": "said", "start": 20.0, "end": 28.0, "signals": {"laughter": 0.8}},
        {**base, "id": "voice", "start": 40.0, "end": 48.0, "signals": {"voice_laughter": 0.7}},
        {**base, "id": "heard", "start": 60.0, "end": 68.0,
         "signals": {"events": {"laughter": 0.9}}},
        {**base, "id": "fast", "start": 80.0, "end": 88.0, "signals": {"speed": 0.9}},
    ]  # fmt: skip
    wins = context.vlm_windows(
        {"windows": [{"source": A, "start": 0.0, "end": 8.0, "funny_score": 8}]}
    )
    return context.MomentTable(cands, [], wins)


def test_funniest_funnier_and_laughing_find_the_funny_and_laughter_moments() -> None:
    """#1371: a form of funny or laugh finds the funny, laughter and voice_laughter cues and a
    heard laugh, whatever the form; "funniest" alone found nothing."""
    t = funny_table()
    for word in ("funniest", "funnier", "funny", "laughing", "laughs", "laugh"):
        assert set(t.find(f"the {word} bits")) == {"fun", "said", "voice", "heard"}, word
    for cue in ("funny", "laughter", "voice_laughter"):
        assert context._names("funniest", cue) and context._names("laughing", cue)
    assert t.find("speed") == ["fast"]  # the other moment is found by its own cue


def test_words_like_funny_or_laugh_that_are_not_them_find_nothing_funny() -> None:
    t = funny_table()
    assert t.find("funnel") == [] and t.find("refund") == [] and t.find("slaughter") == []
    assert not context._names("funding", "funny") and not context._names("speed", "laughter")
    assert not context._names("funniest", "speed") and not context._names("laughing", "transit")
    # #1371 F3: only the marked stems match by the search word's prefix
    assert not context._names("opener", "fast_open") and not context._names("opening", "fast_open")
    assert not context._names("cabinet", "indoor_break")
    assert not context._names("insider", "indoor_break")
    assert not context._names("lifting", "transit") and not context._names("lifted", "transit")
    heard = {"id": "yell", "source": A, "start": 0.0, "end": 8.0, "score": 50, "label": "ride",
             "signals": {"events": {"scream": 0.9}}}  # fmt: skip
    yell = context.MomentTable([heard], [])
    assert yell.find("cream") == [] and yell.find("scream") == ["yell"]


def test_a_text_word_matches_whole_words_by_prefix() -> None:
    """#663: "air" in a summary or transcript finds air, airs and airtime, not chair."""
    base = {"source": A, "start": 0.0, "end": 8.0, "score": 50, "label": "ride"}
    cands = [
        {**base, "id": "chair", "score": 90, "transcript": "sat on the chair lift"},
        {**base, "id": "big", "transcript": "huge air off the kicker"},
        {**base, "id": "airs", "label": "two airs"},
        {**base, "id": "long", "vision_label": "long airtime"},
        {**base, "id": "kind", "kind": "jump_air"},
    ]
    t = context.MomentTable(cands, [])
    assert t.find("air") == ["big", "airs", "long", "kind"]
    assert t.find("chair") == ["chair"]
    assert t.find("jump") == ["kind"]
    assert t.find("hair") == []
    # a script without spaces keeps matching inside a run of text
    cjk = context.MomentTable([{**base, "id": "cjk", "transcript": "我们去滑雪板吧"}], [])
    assert cjk.find("滑雪板") == ["cjk"]


def test_a_row_carries_compact_cues_seen_heard_and_kind() -> None:
    t = table()
    row = t.row("c3")
    assert row["kind"] == "carve"
    cues = row["cues"]
    assert list(cues)[:4] == ["fast_open", "carve", "speed", "trees"]
    assert len(cues) <= context.TABLE_CUES and all(isinstance(v, int) for v in cues.values())
    assert all(0 < v <= 10 for v in cues.values()) and "vlm" not in cues and "voice" not in cues
    assert row["seen"] == "Rider carves down a wide groomed run past snowy pines."
    full = t.row("c3", full=True)
    assert len(full["cues"]) > len(cues) and full["cues"]["funny"] == 1
    assert t.row("c1")["heard"] == ["laughter"]
    assert "cues" not in t.row("c1")
    assert t.row("c2")["cues"] == {"vision": 6} and "seen" not in t.row("c2")  # label says it
    assert t.row("v001")["kind"] == "view"  # #635 visual pool kinds show in the compact row


def test_heard_laughter_follows_the_shared_rule_and_a_scream_any_level() -> None:
    def heard(**events: float) -> list[str]:
        cand = {**CANDS[0], "signals": {"events": events}}
        return context.MomentTable([cand], []).row("c1").get("heard", [])

    assert heard(laughter=0.05) == []  # below LAUGH_STRONG: not heard
    assert heard(laughter=0.12) == ["laughter"]
    assert heard(laughter=0.05, scream=0.02) == ["scream"]


def test_malformed_signals_do_not_break_the_heard_cue() -> None:
    for signals in ("loud", {"events": "x"}, {"events": {"laughter": "high", "scream": None}}):
        cand = {**CANDS[0], "signals": signals}
        assert context.MomentTable([cand], []).row("c1").get("heard", []) == []


def test_seen_is_cut_in_the_table_and_whole_in_get_moment() -> None:
    long = {**EVENTS["windows"][0], "summary": "x" * 500}
    t = context.MomentTable(list(CANDS), [], context.vlm_windows({"windows": [long]}))
    assert len(t.row("c3")["seen"]) == context.SEEN_CHARS + 1  # with the ellipsis
    assert t.row("c3", full=True)["seen"] == "x" * 500


def test_a_row_stays_small() -> None:
    """The table rows grow by a bounded amount: every field present, at most ~300 characters
    over the label, file, times and transcript snippet."""
    t = table()
    for real in t.rank:
        line = json.dumps(t.row(real), ensure_ascii=False, separators=(",", ":"))
        assert len(line) <= 330, line


def test_generic_labels_give_way_to_what_the_vision_model_saw() -> None:
    t = table([{"id": "c2", "source": A, "start": 40.0, "end": 50.0, "label": "action-moment"}])
    assert t.row("c2")["label"] == "smooth skiing run"  # vision_label
    assert t.row("c4")["label"] == "transit ride"  # signals.events.vlm.label
    assert t.row("c1")["label"] == "big laugh"  # a real label stays
    assert t.row("c3")["label"] == "carve"
    assert '"label": "smooth skiing run"' in context.sequence_block(t).replace('":"', '": "')
    # the events.json window label when the candidate has nothing of its own
    bare = {"id": "z", "source": B, "start": 6.0, "end": 12.0, "label": "loud-moment"}
    assert context.MomentTable([bare], [], context.vlm_windows(EVENTS)).row("z")["label"] == (
        "fast groomer"
    )
    assert context.shown_label("vlm", {}) == "vlm"  # nothing better
    assert context.shown_label("", {"vision_label": " static  group shot "}) == "static group shot"
    renamed = table([{"id": "c2", "source": A, "start": 40.0, "end": 50.0, "label": "my pick"}])
    assert renamed.row("c2")["label"] == "my pick"  # the user's own name stays


def test_the_moments_list_shows_the_same_label_and_keeps_the_analysis_one() -> None:
    hl = {"candidates": [dict(c) for c in CANDS]}
    view = moments_view(hl)["candidates"]
    assert [c["display_label"] for c in view] == [
        "big laugh", "smooth skiing run", "carve", "transit ride", "view",
    ]  # fmt: skip
    assert [c["label"] for c in view] == [c["label"] for c in CANDS]
    assert hl["candidates"][1]["label"] == "action-moment"  # highlights.json is not changed


def test_the_rules_name_only_the_cues_the_project_has() -> None:
    """#634 F6: a gaming or funny project gets no action-cam cue names or searches."""
    funny = [{**CANDS[0], "signals": {"laughter": 0.8, "events": {"laughter": 0.3}}}]
    rules = context.rules(context.MomentTable(funny, []))
    assert f"laughter ({context.CUE_HELP['laughter']})" in rules and "heard (" in rules
    for word in ("beauty", "transit", "airtime", "bloopers", "steady action", "seen (", "kind ("):
        assert word not in rules, word
    bare = context.rules(context.MomentTable([{**CANDS[0], "signals": {}}], []))
    for field in ("kind (", "seen (", "heard (", "laughter ("):
        assert field not in bare, field
    assert "find_moments" in bare  # the search is still offered
    crash = [{**CANDS[0], "signals": {"crash": 0.9, "events": {"laughter": 0.2}}}]
    crash_rules = context.rules(context.MomentTable(crash, []))
    assert "bloopers" in crash_rules and "laughter heard" in crash_rules
    quiet = context.rules(context.MomentTable([{**CANDS[0], "signals": {"crash": 0.9}}], []))
    assert "bloopers" in quiet and "laughter heard" not in quiet


def test_a_turn_searches_the_windows_of_its_project() -> None:
    proj = session.Project(list(CANDS), [], durations(), "", "k", context.vlm_windows(EVENTS))
    seen: list[str] = []

    def step(msgs):
        # the search result is sent whole; only a later round may leave it out for space, and
        # the request log shares the message dicts, so read it now
        seen.append(msgs[-1]["content"])
        return call("find_moments", query="laugh")

    provider = FakeProvider([call("find_moments", query="valley view"), step])
    turn = session.Turn(provider, proj, "find the valley view")
    turn.start()
    assert turn.done.wait(10)
    result = seen[0]
    assert '"label": "view"' in result and "valley" in result
    assert "scenic_vista" in result
