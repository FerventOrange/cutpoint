"""The self-checks of a finished analysis (#1073): five read-only checks that warn when a
detection silently failed. Synthetic highlights.json / events.json objects; no ranking pinned."""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import pytest

from cutpoint import cache, jsonout, rerank, selfcheck
from cutpoint.events import scoring
from cutpoint.styles import get_style
from cutpoint.ui import REFINE_WARNINGS, Job, _note_warnings
from event_candidates_helpers import project_of, write_events
from test_rerank import lite_layers as lite_layers
from test_rerank import make_project


# --------------------------------------------------------------------------- builders
def hl_of(cands: list[dict[str, Any]] | None = None, **top: Any) -> dict[str, Any]:
    return {
        "style": "gaming",
        "style_base": "gaming",
        "suggested_top": 0,
        "sources": [{"path": "D:/v/a.mp4"}],
        "settings": {},
        "candidates": cands or [],
        **top,
    }


def ev_of(
    stats: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    tags: list[str] | None = ("me",),  # type: ignore[assignment]
) -> dict[str, Any]:
    ocr: dict[str, Any] = {"tags": list(tags)} if tags else {}
    return {
        "settings": {"ocr": ocr},
        "sources": ["D:/v/a.mp4"],
        "stats": {"ocr": stats if stats is not None else {}},
        "events": events or [],
    }


def stat(lines: int, hours: float, *, frames: int = 100, menu: int = 0) -> dict[str, Any]:
    return {
        "frames": frames,
        "menu_frames": menu,
        "feed_regions": {"r0": {"label": "feed", "lines": lines, "hours": hours}},
    }


def chat_stat(bands: list[dict[str, Any]], *, hours: float = 1.0) -> dict[str, Any]:
    region = {"label": "chat", "lines": 9000, "hours": hours, "bands": bands}
    return {"frames": 100, "menu_frames": 0, "feed_regions": {"r0": region}}


def codes(found: list[dict[str, Any]]) -> list[str]:
    return [f["code"] for f in found]


def cand(i: int, label: str = "x", **signals: Any) -> dict[str, Any]:
    return {
        "id": f"h{i:03d}",
        "source": "D:/v/a.mp4",
        "start": i * 100.0,
        "end": i * 100.0 + 10,
        "label": label,
        "signals": signals,
    }


# --------------------------------------------------------------------------- feed_quiet
def test_feed_quiet_triggers_on_a_slow_feed() -> None:
    found = selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": stat(22, 1.0)}))
    assert codes(found) == ["feed_quiet"]
    assert found[0]["files"] == ["D:/v/a.mp4"]


@pytest.mark.parametrize(
    "st",
    [
        stat(300, 1.0),  # a working feed
        stat(10, 0.2),  # too little gameplay for a rate
        stat(150, 2.0, menu=50),  # 150 lines in 1 gameplay hour (menu frames excluded)
    ],
)
def test_feed_quiet_stays_quiet_below_the_threshold(st: dict[str, Any]) -> None:
    assert selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": st})) == []


def test_feed_quiet_counts_gameplay_hours_not_menu_hours() -> None:
    # 80 lines over 2 h looks quiet (40/h) but 3/4 of it is menu: 160/h of gameplay
    assert selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": stat(80, 2.0, menu=75)})) == []


@pytest.mark.parametrize("ev", [{}, {"stats": {}}, {"stats": {"ocr": {"a.mp4": {}}}}])
def test_feed_quiet_skips_a_file_without_the_keys(ev: dict[str, Any]) -> None:
    assert selfcheck.feed_quiet(hl_of(), ev) == []
    assert "feed_quiet" not in codes(selfcheck.run(hl_of(), ev))


def test_feed_checks_apply_to_gaming_only() -> None:
    hl = hl_of(style="funny", style_base="funny")
    assert selfcheck.feed_quiet(hl, ev_of({"a.mp4": stat(1, 1.0)})) == []


def test_a_file_without_style_is_checked_as_its_fallback_style() -> None:
    # hand-made: no style, no style_base; the detection chose gaming (#1015)
    hl = hl_of(detection={"style": "gaming"})
    del hl["style"], hl["style_base"]
    assert codes(selfcheck.feed_quiet(hl, ev_of({"a.mp4": stat(22, 1.0)}))) == ["feed_quiet"]


# --------------------------------------------------------------------------- feed_missing
def no_region() -> dict[str, Any]:
    return {"frames": 100, "menu_frames": 0, "feed_regions": {}}


def vlm_kills(n: int, source: str = "D:/v/a.mp4") -> list[dict[str, Any]]:
    return [
        {"kind": "vlm", "source": source, "description": "The player kills an enemy."}
        for _ in range(n)
    ]


def test_feed_missing_triggers_with_tags_no_region_and_kills_described() -> None:
    ev = ev_of({"a.mp4": no_region()}, vlm_kills(selfcheck.KILLS_MIN_VLM_MENTIONS))
    found = selfcheck.feed_missing(hl_of(), ev)
    assert codes(found) == ["feed_missing"] and found[0]["files"] == ["D:/v/a.mp4"]
    assert "--discover-regions" in found[0]["hint"]


def test_feed_missing_stays_quiet_in_a_game_without_kills() -> None:
    """player_tags is a global setting: a walking sim with no kills must not warn."""
    quiet = ev_of({"a.mp4": no_region()}, vlm_kills(selfcheck.KILLS_MIN_VLM_MENTIONS - 1))
    assert selfcheck.feed_missing(hl_of(), quiet) == []
    elsewhere = ev_of({"a.mp4": no_region()}, vlm_kills(30, "D:/v/b.mp4"))  # another source
    assert selfcheck.feed_missing(hl_of(), elsewhere) == []


def test_same_named_sources_are_checked_by_their_own_stats_key(home) -> None:
    """#1085 A148: two rec.mp4 sources have stats keys of their own (rec.mp4~digest); only the
    one the vision model saw kills in warns, by its file name and path."""
    from cutpoint.events.menu_spans import ocr_stats_key  # noqa: PLC0415

    x, y = "D:/x/rec.mp4", "D:/y/rec.mp4"
    kx, ky = ocr_stats_key(x, [x, y]), ocr_stats_key(y, [x, y])
    assert kx != ky and "~" in kx
    told = vlm_kills(selfcheck.KILLS_MIN_VLM_MENTIONS, x)
    seen = [{"kind": "vlm", "source": y, "description": "A quiet walk."}] * 3

    def ev(stats: dict[str, Any]) -> dict[str, Any]:
        return {**ev_of(stats, [*told, *seen]), "sources": [x, y]}

    hl = hl_of(sources=[{"path": x}, {"path": y}])
    quiet = selfcheck.feed_quiet(hl, ev({kx: stat(22, 1.0), ky: stat(22, 1.0)}))
    assert codes(quiet) == ["feed_quiet"] and quiet[0]["files"] == [x]  # y: no kill feed
    assert "rec.mp4: 22 lines" in quiet[0]["message"] and "~" not in quiet[0]["message"]
    missing = selfcheck.feed_missing(hl, ev({kx: no_region(), ky: no_region()}))
    assert codes(missing) == ["feed_missing"] and missing[0]["files"] == [x]
    assert "found in rec.mp4, so" in missing[0]["message"]


def with_vlm(ev: dict[str, Any]) -> dict[str, Any]:
    ev["settings"]["layers"] = ["audio", "ocr", "vlm"]
    return ev


def test_feed_quiet_stays_quiet_in_a_game_without_kills() -> None:
    """With the VLM layer run and no kills described, a quiet feed is no kill feed at all."""
    stats = {"a.mp4": stat(22, 1.0)}
    quiet = with_vlm(ev_of(stats, vlm_kills(selfcheck.KILLS_MIN_VLM_MENTIONS - 1)))
    assert selfcheck.feed_quiet(hl_of(), quiet) == []
    # kills described in another source say nothing about this one: it was not described at all
    other = with_vlm(ev_of(stats, vlm_kills(30, "D:/v/b.mp4")))
    assert codes(selfcheck.feed_quiet(hl_of(), other)) == ["feed_quiet"]


def test_feed_quiet_still_fires_when_the_vlm_described_nothing() -> None:
    """The vision model was requested but unavailable: no description, no skip."""
    unavailable = with_vlm(ev_of({"a.mp4": stat(22, 1.0)}, []))
    assert codes(selfcheck.feed_quiet(hl_of(), unavailable)) == ["feed_quiet"]


def test_feed_quiet_stays_quiet_when_the_vlm_described_a_source_without_kills() -> None:
    calm = [{"kind": "vlm", "source": "D:/v/a.mp4", "description": "The player walks."}] * 5
    assert selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": stat(22, 1.0)}, calm)) == []


def test_feed_quiet_fires_on_a_silent_feed_where_the_rest_of_the_hud_is_read() -> None:
    """#1491: the feed region reads nothing, the source's banners and score are read, and the
    vision model's descriptions mention few kills: the feed region failed, not the game."""
    calm = [{"kind": "vlm", "source": "D:/v/a.mp4", "description": "The player walks."}] * 5
    hud = [
        {"kind": "ocr", "type": t, "label": x, "source": "D:/v/a.mp4", "details": {"region": "big"}}
        for t, x in [("banner", "ROUND WON"), ("banner", "VICTORY")] * 3
    ]
    found = selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": stat(0, 1.0)}, calm + hud))
    assert codes(found) == ["feed_quiet"] and found[0]["files"] == ["D:/v/a.mp4"]
    assert "a.mp4: 0 lines" in found[0]["message"]
    # the feed's own rows are not the rest of the HUD
    feed = [h | {"details": {"region": "r0"}} for h in hud]
    assert selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": stat(0, 1.0)}, calm + feed)) == []


def test_feed_quiet_does_not_count_multikills_as_kill_game_evidence() -> None:
    """Multikills are built from feed kills: only payoff banners outside the feed count."""
    calm = [{"kind": "vlm", "source": "D:/v/a.mp4", "description": "The player walks."}] * 5
    hud = [
        {
            "kind": "ocr",
            "type": "multikill",
            "label": "DOUBLE KILL (Ash, Bo)",
            "source": "D:/v/a.mp4",
            "details": {"region": "big"},
        }
    ] * 5
    assert selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": stat(0, 1.0)}, calm + hud)) == []


def test_feed_quiet_skips_a_calm_source_whose_hud_reads_no_kill_game_evidence() -> None:
    """Notices and score changes show in games without kills too: no reason to doubt the VLM."""
    calm = [{"kind": "vlm", "source": "D:/v/a.mp4", "description": "The player walks."}] * 5
    hud = [
        {"kind": "ocr", "type": t, "label": x, "source": "D:/v/a.mp4", "details": {"region": r}}
        for t, x, r in [("notice", "LAP 2", "n0"), ("score", "1 > 2", "score")] * 5
    ]
    assert selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": stat(0, 1.0)}, calm + hud)) == []


def test_feed_quiet_still_fires_when_kills_are_described() -> None:
    siege = with_vlm(ev_of({"a.mp4": stat(22, 1.0)}, vlm_kills(72)))
    assert codes(selfcheck.feed_quiet(hl_of(), siege)) == ["feed_quiet"]
    # no VLM layer ran: the check behaves as before
    assert codes(selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": stat(22, 1.0)}))) == ["feed_quiet"]


def test_feed_missing_hint_names_the_preset_fix() -> None:
    ev = ev_of({"a.mp4": no_region()}, vlm_kills(30))
    hint = selfcheck.feed_missing(hl_of(), ev)[0]["hint"]
    assert "hud_presets" in hint and "proposal.json" in hint


@pytest.mark.parametrize(
    "ev",
    [
        ev_of({"a.mp4": no_region()}, vlm_kills(30), tags=None),  # no player_tags
        ev_of({"a.mp4": stat(300, 1.0)}, vlm_kills(30)),  # a region exists
        ev_of({"a.mp4": {"frames": 100, "menu_frames": 100, "feed_regions": {}}}, vlm_kills(30)),
        ev_of({"a.mp4": {"frames": 100, "menu_frames": 0}}, vlm_kills(30)),  # older file
        {},
    ],
)
def test_feed_missing_stays_quiet(ev: dict[str, Any]) -> None:
    assert selfcheck.feed_missing(hl_of(), ev) == []


# --------------------------------------------------------------------------- kills_uncredited
def kill(credited: bool = False) -> dict[str, Any]:
    return {"kind": "ocr", "type": "kill", "details": {"player_kill": credited}}


def test_kills_uncredited_triggers_on_feed_kills_nobody_credited() -> None:
    found = selfcheck.kills_uncredited(hl_of(), ev_of(events=[kill() for _ in range(5)]))
    assert codes(found) == ["kills_uncredited"] and "5 kill" in found[0]["message"]


def test_kills_uncredited_triggers_on_vlm_kill_descriptions() -> None:
    vlm = [{"kind": "vlm", "description": "He killed two players"} for _ in range(10)]
    found = selfcheck.kills_uncredited(hl_of(), ev_of(events=vlm))
    assert codes(found) == ["kills_uncredited"] and "vision model" in found[0]["message"]


def test_kills_uncredited_hint_names_the_feed_when_it_read_no_kills() -> None:
    vlm = [{"kind": "vlm", "description": "He killed two players"} for _ in range(10)]
    hl = hl_of()
    before = json.dumps(hl, sort_keys=True)
    found = selfcheck.kills_uncredited(hl, ev_of(events=vlm))
    assert codes(found) == ["kills_uncredited"]
    assert "read no kills" in found[0]["message"]
    assert "HUD preset" in found[0]["hint"] and "webcam" in found[0]["hint"]
    assert "player_tags" not in found[0]["hint"] and "player_popup" in found[0]["hint"]
    assert json.dumps(hl, sort_keys=True) == before  # the ranking is unchanged


def test_kills_uncredited_hint_names_player_tags_when_the_feed_read_kills() -> None:
    vlm = [{"kind": "vlm", "description": "He killed two players"} for _ in range(10)]
    found = selfcheck.kills_uncredited(hl_of(), ev_of(events=[kill(), *vlm]))
    assert codes(found) == ["kills_uncredited"]
    assert "player_tags" in found[0]["hint"]
    assert "read no kills" not in found[0]["message"]


@pytest.mark.parametrize(
    "ev, hl",
    [
        (ev_of(events=[kill() for _ in range(4)]), hl_of()),  # below the read threshold
        (ev_of(events=[{"kind": "vlm", "description": "kill"}] * 9), hl_of()),  # below VLM
        (ev_of(events=[kill() for _ in range(5)], tags=None), hl_of()),  # no player_tags
        (ev_of(events=[kill(True)] + [kill() for _ in range(5)]), hl_of()),  # one credited
        (
            ev_of(events=[kill() for _ in range(5)]),
            hl_of([cand(1, events={"player_kills": 1})]),  # credited in a candidate
        ),
    ],
)
def test_kills_uncredited_stays_quiet(ev: dict[str, Any], hl: dict[str, Any]) -> None:
    assert selfcheck.kills_uncredited(hl, ev) == []


def _two_sources(
    kills_a: list[dict[str, Any]], mentions: dict[str, int]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sources a.mp4 and b.mp4; ``mentions`` the vision kill descriptions per file."""
    vlm = [
        {"kind": "vlm", "source": f"D:/v/{n}", "description": "He killed two players"}
        for n, k in mentions.items()
        for _ in range(k)
    ]
    kills = [{**k, "source": "D:/v/a.mp4"} for k in kills_a]
    ev = ev_of(events=[*kills, *vlm])
    ev["sources"] = ["D:/v/a.mp4", "D:/v/b.mp4"]
    hl = hl_of()
    hl["sources"] = [{"path": "D:/v/a.mp4"}, {"path": "D:/v/b.mp4"}]
    return hl, ev


def test_kills_uncredited_names_a_source_whose_feed_read_no_kills_beside_a_credited_one() -> None:
    hl, ev = _two_sources([kill(True)], {"b.mp4": 10})
    found = selfcheck.kills_uncredited(hl, ev)
    assert codes(found) == ["kills_uncredited"]
    assert "b.mp4" in found[0]["message"] and "10 kill(s)" in found[0]["message"]
    assert found[0]["files"] == ["D:/v/b.mp4"]
    assert "player_tags" not in found[0]["hint"]
    ev["settings"]["ocr"]["tags"] = ["me"]
    assert selfcheck.feed_state({**ev, "stats": {"ocr": {"a.mp4": stat(500, 1.0)}}}, hl) == "read"


def test_kills_uncredited_stays_quiet_for_a_source_under_the_vlm_threshold() -> None:
    hl, ev = _two_sources([kill(True)], {"b.mp4": 9})
    assert selfcheck.kills_uncredited(hl, ev) == []


def test_kills_uncredited_names_every_source_whose_feed_read_no_kills() -> None:
    hl, ev = _two_sources([], {"a.mp4": 10, "b.mp4": 12})
    found = selfcheck.kills_uncredited(hl, ev)
    assert codes(found) == ["kills_uncredited"] and "a.mp4, b.mp4" in found[0]["message"]
    assert "22 kill(s)" in found[0]["message"]
    assert found[0]["files"] == ["D:/v/a.mp4", "D:/v/b.mp4"]


def test_kills_uncredited_names_the_feed_when_mentions_are_thin_across_sources() -> None:
    hl, ev = _two_sources([], {"a.mp4": 6, "b.mp4": 6})
    found = selfcheck.kills_uncredited(hl, ev)
    assert codes(found) == ["kills_uncredited"] and "a.mp4, b.mp4" in found[0]["message"]
    assert "12 kill(s)" in found[0]["message"] and "player_tags" not in found[0]["hint"]
    assert found[0]["files"] == ["D:/v/a.mp4", "D:/v/b.mp4"]


def test_kills_uncredited_adds_the_player_tags_advice_for_few_uncredited_kills() -> None:
    hl, ev = _two_sources([kill() for _ in range(3)], {"a.mp4": 10, "b.mp4": 10})
    found = selfcheck.kills_uncredited(hl, ev)
    assert found[0]["files"] == ["D:/v/b.mp4"] and "player_tags" in found[0]["hint"]


def test_kills_uncredited_tells_same_named_sources_apart() -> None:
    vlm = [
        {"kind": "vlm", "source": "D:/x/clip.mp4", "description": "He killed two players"}
        for _ in range(10)
    ]
    ev = ev_of(events=[{**kill(True), "source": "D:/y/clip.mp4"}, *vlm])
    ev["sources"] = ["D:/x/clip.mp4", "D:/y/clip.mp4"]
    hl = hl_of()
    hl["sources"] = [{"path": p} for p in ev["sources"]]
    found = selfcheck.kills_uncredited(hl, ev)
    assert codes(found) == ["kills_uncredited"] and found[0]["files"] == ["D:/x/clip.mp4"]


def test_kills_uncredited_adds_the_player_tags_advice_when_other_kills_are_uncredited() -> None:
    hl, ev = _two_sources([kill() for _ in range(5)], {"b.mp4": 10})
    found = selfcheck.kills_uncredited(hl, ev)
    assert codes(found) == ["kills_uncredited"] and found[0]["files"] == ["D:/v/b.mp4"]
    assert "HUD preset" in found[0]["hint"] and "player_tags" in found[0]["hint"]


def test_kills_uncredited_skips_an_old_file() -> None:
    assert selfcheck.kills_uncredited(hl_of(), {}) == []


# --------------------------------------------------------------------------- signal_dominates
def kw(i: int, phrase: str = "oh no") -> dict[str, Any]:
    return cand(i, keywords=[phrase])


def ev_cand(i: int, kind: str = "banners", **extra: Any) -> dict[str, Any]:
    return cand(i, events={kind: 1}, **extra)


def test_signal_dominates_triggers_when_one_event_kind_is_behind_most_moments() -> None:
    found = selfcheck.signal_dominates(hl_of([ev_cand(i) for i in range(1, 11)]), None)
    assert codes(found) == ["signal_dominates"] and "'banners' in 10" in found[0]["message"]


def test_signal_dominates_ignores_keyword_phrases() -> None:
    """A phrase said often is what a talker says (owner decision: detections only)."""
    cands = [cand(i, keywords=["oh my god"]) for i in range(1, 11)]
    assert selfcheck.signal_dominates(hl_of(cands), None) == []


def test_signal_dominates_stays_quiet_for_a_spread_of_reasons() -> None:
    kinds = ["banners", "explosions", "announcements", "teamkills", "self_kills"]
    cands = [ev_cand(i, kinds[i % 5]) for i in range(1, 11)]
    assert selfcheck.signal_dominates(hl_of(cands), None) == []


def test_signal_dominates_needs_more_than_half() -> None:
    cands = [ev_cand(i) for i in range(1, 6)] + [ev_cand(i, "explosions") for i in range(6, 11)]
    assert selfcheck.signal_dominates(hl_of(cands), None) == []


def test_signal_dominates_floor_is_ten_moments() -> None:
    nine = [ev_cand(i) for i in range(1, 10)]
    assert selfcheck.signal_dominates(hl_of(nine), None) == []  # fewer than 10 candidates
    cands = [ev_cand(i) for i in range(1, 7)] + [cand(i, events={f"k{i}": 1}) for i in range(7, 21)]
    # suggested_top 3 is lifted to 10: 6 of the top 10 share the kind -> triggers
    assert codes(selfcheck.signal_dominates(hl_of(cands, suggested_top=3), None)) == [
        "signal_dominates"
    ]
    assert len(selfcheck.top_moments(hl_of(cands, suggested_top=3))) == 10
    assert len(selfcheck.top_moments(hl_of(cands, suggested_top=15))) == 15
    assert len(selfcheck.top_moments(hl_of(cands))) == 20  # no suggested_top: the default


def test_signal_dominates_counts_event_evidence_and_ocr_text() -> None:
    cands = [cand(i, events={"explosions": 2}) for i in range(1, 11)]
    assert "explosions" in selfcheck.signal_dominates(hl_of(cands), None)[0]["message"]
    plain = [cand(i) for i in range(1, 11)]
    ocr = [
        {"kind": "ocr", "source": "D:/v/a.mp4", "start": i * 100.0 + 1, "label": "Victory"}
        for i in range(1, 11)
    ]
    found = selfcheck.signal_dominates(hl_of(plain), ev_of(events=ocr))
    assert "'victory'" in found[0]["message"]


def test_signal_dominates_skips_candidates_without_signals() -> None:
    cands = [{"id": f"h{i}", "label": "x"} for i in range(12)]
    assert selfcheck.signal_dominates(hl_of(cands), None) == []


# --------------------------------------------------------------------------- label_dominates
def labelled(labels: list[str]) -> dict[str, Any]:
    return hl_of([{"id": f"h{i}", "label": lb} for i, lb in enumerate(labels)])


def test_label_dominates_triggers() -> None:
    found = selfcheck.label_dominates(labelled(["banners"] * 10 + [f"l{i}" for i in range(30)]))
    assert codes(found) == ["label_dominates"] and "'banners' on 10 of 40" in found[0]["message"]


def test_label_dominates_below_threshold_and_few_candidates() -> None:
    assert selfcheck.label_dominates(labelled(["banners"] * 5 + [f"l{i}" for i in range(35)])) == []
    assert (
        selfcheck.label_dominates(labelled(["banners"] * 20 + [f"l{i}" for i in range(10)])) == []
    )


@pytest.mark.parametrize(
    "label",
    ["gaming-moment", "loud-moment", "action-cam-moment", "vlm", "laughter", "cheering", "laugh"],
)
def test_label_dominates_ignores_fallback_and_reaction_labels(label: str) -> None:
    assert selfcheck.label_dominates(labelled([label] * 30 + [f"l{i}" for i in range(10)])) == []


def test_label_dominates_ignores_a_keyword_phrase_label() -> None:
    cands = [cand(i, "oh-my-god", keywords=["oh my god"]) for i in range(40)]
    assert selfcheck.label_dominates(hl_of(cands)) == []
    named = [cand(i, "oh-my-god") for i in range(40)]  # the same label with no keyword behind it
    assert codes(selfcheck.label_dominates(hl_of(named))) == ["label_dominates"]


def test_label_dominates_ignores_the_ascii_keyword_label_of_an_older_analysis() -> None:
    """#1745: such a project got a false warning once slugs kept accents."""
    for label in ("let-s-go", "lets-g\u00f6"):
        cands = [cand(i, label, keywords=["let's g\u00f6"]) for i in range(40)]
        assert selfcheck.label_dominates(hl_of(cands)) == []


def test_label_dominates_skips_action_cam_telemetry_labels() -> None:
    hl = hl_of([cand(i, "carve") for i in range(40)], style="action-cam", style_base="action-cam")
    assert selfcheck.label_dominates(hl) == []


def test_label_dominates_skips_candidates_without_labels() -> None:
    assert selfcheck.label_dominates(hl_of([{"id": f"h{i}"} for i in range(50)])) == []


def sourced(label: str, source: str, keywords: list[str], **extra: Any) -> list[dict[str, Any]]:
    """10 of 40 candidates labelled ``label`` by ``source``, the rest each their own."""
    same = [
        cand(i, label, keywords=keywords) | {"label_source": source, **extra} for i in range(10)
    ]
    return same + [cand(i, f"l{i}") | {"label_source": "event"} for i in range(10, 40)]


def test_label_dominates_reads_a_keyword_label_from_its_source() -> None:
    """#1076: a phrase said in the moment but outside its five keywords names no detection."""
    others = [f"phrase {c}" for c in "bcdef"]
    assert selfcheck.label_dominates(hl_of(sourced("phrase-a", "keyword", others))) == []
    new = sourced("phrase-a", "keyword", others)
    old = [{k: v for k, v in c.items() if k != "label_source"} for c in new]
    assert codes(selfcheck.label_dominates(hl_of(old))) == ["label_dominates"]  # as before


@pytest.mark.parametrize("bad", ["foo", None, 3, [], {}])
def test_label_dominates_ignores_an_unknown_label_source(bad: Any) -> None:
    """A hand-edited or later value is judged like a file without the field, and never raises."""
    others = [f"phrase {c}" for c in "bcdef"]
    for words in (others, ["phrase a"]):  # not said (no warning on main) and said
        plain = sourced("phrase-a", "keyword", words)
        old = [{k: v for k, v in c.items() if k != "label_source"} for c in plain]
        odd = [c | {"label_source": bad} if c["label"] == "phrase-a" else c for c in old]
        assert selfcheck.label_dominates(hl_of(odd)) == selfcheck.label_dominates(hl_of(old))


@pytest.mark.parametrize(
    ("source", "extra"),
    [
        ("event", {}),
        ("keyword", {"label_vlm": "phrase-a", "label_before_vlm": "phrase-a-was"}),
        ("keyword", {"dialogue_title": "Phrase A"}),
    ],
)
def test_label_dominates_counts_a_detection_label_that_is_also_said(
    source: str, extra: dict[str, Any]
) -> None:
    """An events, VLM or dialogue label is a detection's even when the phrase is said too."""
    found = selfcheck.label_dominates(hl_of(sourced("phrase-a", source, ["phrase a"], **extra)))
    assert codes(found) == ["label_dominates"] and "'phrase-a' on 10 of 40" in found[0]["message"]


# --------------------------------------------------------------------------- apply / run
def failing_hl() -> dict[str, Any]:
    return labelled(["banners"] * 10 + [f"l{i}" for i in range(30)])


def test_apply_records_findings_and_clears_them_when_none() -> None:
    hl = failing_hl()
    found = selfcheck.apply(hl, None)
    assert hl["settings"]["self_checks"] == found and codes(found) == ["label_dominates"]
    hl["candidates"] = [{"id": f"h{i}", "label": f"l{i}"} for i in range(20)]
    assert selfcheck.apply(hl, None) == []
    assert "self_checks" not in hl["settings"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("feed_rediscovered", [{"source": "D:/v/a.mp4", "from": "neon-drift", "to": "a"}]),
        (
            "discovery_cut_short",  # #1759
            [
                {
                    "preset": "neon-drift",
                    "sources": ["D:/v/a.mp4"],
                    "steps": ["feed labels"],
                    "tries": 1,
                    "cap": 3,
                }
            ],
        ),
    ],
)
def test_apply_copies_the_settings_records_of_events_json(key: str, value: Any) -> None:
    """#1491: the sources the OCR layer gave a HUD of their own for a misplaced feed reach
    highlights.json, and a later events.json without any clears them; #1759: so do the presets
    a vision timeout left incomplete."""
    ev = ev_of({"a.mp4": stat(400, 1.0)})
    ev["settings"][key] = value
    hl = hl_of()
    selfcheck.apply(hl, ev)
    assert hl["settings"][key] == value
    selfcheck.apply(hl, ev_of({"a.mp4": stat(400, 1.0)}))
    assert key not in hl["settings"]


def test_apply_changes_no_ranking(caplog: pytest.LogCaptureFixture) -> None:
    hl = failing_hl()
    before = copy.deepcopy(hl["candidates"]), hl["suggested_top"]
    selfcheck.apply(hl, ev_of({"a.mp4": stat(1, 1.0)}))
    assert (hl["candidates"], hl["suggested_top"]) == before


def test_apply_logs_a_warning_and_one_json_warning_per_finding(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        caplog.at_level(logging.WARNING, logger="cutpoint.selfcheck"),
        jsonout.run("analyze") as res,
    ):
        selfcheck.apply(failing_hl(), None)
        selfcheck.apply(failing_hl(), None)  # events runs after analyze: it replaces the first
    ours = [w for w in res.warnings if w["code"] == "label_dominates"]
    assert len(ours) == 1 and ours[0]["message"].endswith("check what it reads in events.json")
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2


def test_a_second_apply_without_findings_leaves_no_warning() -> None:
    """edit --events: the events step's clean result replaces the analysis's findings."""
    with jsonout.run("edit") as res:
        selfcheck.apply(failing_hl(), None)
        assert [w["code"] for w in res.warnings] == ["label_dominates"]
        selfcheck.apply(hl_of(), None)
    assert res.warnings == []


def test_apply_without_json_run_does_not_fail() -> None:
    assert not jsonout.active()
    assert codes(selfcheck.apply(failing_hl(), None)) == ["label_dominates"]


def test_run_never_raises_on_an_odd_file() -> None:
    odd_ev = {"stats": {"ocr": {"a.mp4": {"feed_regions": {"r": "x"}, "frames": "n"}}}}
    odd_hl = hl_of([{"label": 3, "signals": "x", "start": "nope"}] * 25)
    assert isinstance(selfcheck.run(odd_hl, odd_ev), list)
    assert selfcheck.run({}, None) == []


# --------------------------------------------------------------------------- wiring
def spy_apply(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any]]:
    calls: list[tuple[Any, Any]] = []
    monkeypatch.setattr(selfcheck, "apply", lambda hl, ev: calls.append((hl, ev)) or [])
    return calls


def test_rerank_ranked_runs_the_self_checks(home, tmp_path, monkeypatch) -> None:
    project = make_project(home, tmp_path)
    hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
    calls = spy_apply(monkeypatch)
    new = rerank.ranked(project, hl, get_style("funny"))
    assert len(calls) == 1 and calls[0][0] is not hl
    assert calls[0][0]["candidates"] == new["candidates"]
    assert isinstance(calls[0][1], dict)  # the events.json object, not None


def test_rerank_keeps_the_label_source(home, tmp_path) -> None:
    """#1076: what named a label survives a re-rank with the id and the label."""
    project = make_project(home, tmp_path)
    hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
    before = {c["id"]: (c["label"], c.get("label_source")) for c in hl["candidates"]}
    new = rerank.ranked(project, hl, get_style("gaming"), check=False)
    after = {
        c["id"]: (c["label"], c.get("label_source")) for c in new["candidates"] if c["id"] in before
    }
    assert after and all(source for _, source in after.values())
    assert after == {k: before[k] for k in after}


def test_rerank_ranked_check_false_runs_no_self_check(home, tmp_path, monkeypatch) -> None:
    """The UI's preview records and warns about nothing."""
    project = make_project(home, tmp_path)
    hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
    calls = spy_apply(monkeypatch)
    new = rerank.ranked(project, hl, get_style("funny"), check=False)
    assert calls == [] and "self_checks" not in new["settings"]


def test_rerank_ranked_records_self_checks_in_the_result(home, tmp_path, monkeypatch) -> None:
    project = make_project(home, tmp_path)
    hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
    finding = {"code": "label_dominates", "message": "m", "hint": "h", "files": []}
    monkeypatch.setattr(selfcheck, "run", lambda hl, ev: [finding])
    new = rerank.ranked(project, hl, get_style("funny"))
    assert new["settings"]["self_checks"] == [finding]


def test_the_events_command_runs_the_self_checks(tmp_path, monkeypatch) -> None:
    proj, src = project_of(tmp_path, [])
    write_events(proj, src, [41.0, 100.0])
    calls = spy_apply(monkeypatch)
    scoring.rescore_highlights(proj)
    assert len(calls) == 1 and isinstance(calls[0][1], dict)
    assert calls[0][1]["events"]


def test_the_events_command_saves_the_findings_without_touching_scores(
    tmp_path, monkeypatch
) -> None:
    proj, src = project_of(tmp_path, [])
    write_events(proj, src, [41.0, 100.0])
    scoring.rescore_highlights(proj)
    plain = cache.load_json(proj / "highlights.json")
    finding = {"code": "feed_quiet", "message": "m", "hint": "h", "files": []}
    monkeypatch.setattr(selfcheck, "run", lambda hl, ev: [finding])
    scoring.rescore_highlights(proj)
    flagged = cache.load_json(proj / "highlights.json")
    assert flagged["settings"]["self_checks"] == [finding]
    assert [(c["id"], c["score"]) for c in flagged["candidates"]] == [
        (c["id"], c["score"]) for c in plain["candidates"]
    ]


# --------------------------------------------------------------------------- refreshed on rewrite
def feed_kills(src: str, credited: bool, n: int = 6) -> list[dict[str, Any]]:
    return [
        {
            "source": src,
            "start": 10.0 + 20 * i,
            "end": 13.0 + 20 * i,
            "kind": "ocr",
            "type": "kill",
            "label": "Ash > Bob",
            "player": credited,
            "player_kill": credited,
            "player_death": False,
            "teamkill": False,
        }
        for i in range(n)
    ]


def set_kills(project: Any, credited: bool) -> None:
    path = project / "events.json"
    ev = json.loads(path.read_text(encoding="utf-8"))
    ev["settings"] = {**ev.get("settings", {}), "ocr": {"tags": ["me"]}}
    ev["events"] = feed_kills(ev["sources"][0], credited)
    path.write_text(json.dumps(ev), encoding="utf-8")


def saved_checks(project: Any) -> list[str]:
    hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
    return codes(hl["settings"].get("self_checks") or [])


def test_rerank_save_drops_a_finding_that_no_longer_holds(home, tmp_path) -> None:
    project = make_project(home, tmp_path)
    set_kills(project, credited=False)
    rerank.rerank(project, get_style("gaming"))
    assert saved_checks(project) == ["kills_uncredited"]
    set_kills(project, credited=True)  # kill credit changed (player_tags fixed, feed re-read)
    with jsonout.run("rerank") as res:
        rerank.rerank(project, get_style("gaming"))
    assert saved_checks(project) == []
    assert "kills_uncredited" not in [w["code"] for w in res.warnings]
    hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
    assert "self_checks" not in hl["settings"]


def test_rerank_save_keeps_a_finding_that_still_holds(home, tmp_path) -> None:
    project = make_project(home, tmp_path)
    set_kills(project, credited=False)
    rerank.rerank(project, get_style("gaming"))
    rerank.rerank(project, get_style("gaming"))
    assert saved_checks(project) == ["kills_uncredited"]


def test_rerank_dry_run_writes_nothing(home, tmp_path) -> None:
    project = make_project(home, tmp_path)
    set_kills(project, credited=False)
    before = (project / "highlights.json").read_bytes()
    rerank.rerank(project, get_style("gaming"), dry_run=True)
    assert (project / "highlights.json").read_bytes() == before
    assert not (project / "highlights.before-rerank.json").exists()


def test_rerank_of_an_old_file_without_self_checks_does_not_crash(home, tmp_path) -> None:
    project = make_project(home, tmp_path)
    hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
    hl["settings"].pop("self_checks", None)
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    rerank.rerank(project, get_style("gaming"))
    assert saved_checks(project) == []


def test_the_events_command_drops_a_finding_that_no_longer_holds(tmp_path) -> None:
    proj, src = project_of(tmp_path, [])
    hl = cache.load_json(proj / "highlights.json")
    hl["style_base"] = "gaming"
    cache.save_json(proj / "highlights.json", hl)

    def write(credited: bool) -> None:
        events = feed_kills(str(src), credited)
        cache.save_json(
            proj / "events.json",
            {
                "settings": {"ocr": {"tags": ["me"]}},
                "events": events,
                "windows": [],
                "sources": [str(src)],
            },
        )

    write(False)
    scoring.rescore_highlights(proj)
    assert saved_checks(proj) == ["kills_uncredited"]
    write(True)
    scoring.rescore_highlights(proj)
    assert saved_checks(proj) == []


# --------------------------------------------------------------------------- ui
@pytest.mark.parametrize("code", selfcheck.CODES)
def test_every_self_check_code_is_a_refine_warning(code: str) -> None:
    assert code in REFINE_WARNINGS


def test_a_self_check_warning_reaches_the_job_log() -> None:
    job = Job("p", "analyze")
    job.result = {
        "warnings": [
            {"code": "feed_quiet", "message": "feed reads nothing. Check it", "files": ["a.mp4"]}
        ]
    }
    _note_warnings(job)
    assert any(line.endswith("feed reads nothing. Check it (a.mp4)") for line in job.logs)


def test_json_warning_is_not_noted_twice_when_the_cli_line_is_in_the_log() -> None:
    job = Job("p", "analyze")
    job.note("WARNING", "feed reads nothing. Check it")
    job.result = {
        "warnings": [{"code": "feed_quiet", "message": "feed reads nothing. Check it", "files": []}]
    }
    n = len(job.logs)
    _note_warnings(job)
    assert len(job.logs) == n


LOG_BAND = {"y0": 300, "y1": 400, "text_h": 20, "lines": 22, "label": "feed"}
CHAT_BAND = {"y0": 0, "y1": 300, "text_h": 20, "lines": 8978, "label": "chat"}


def test_a_chat_region_with_a_kept_band_counts_as_a_read_feed() -> None:
    # a game log under stream chat (#1532): the log's 22 lines in 1 gameplay hour are quiet
    found = selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": chat_stat([CHAT_BAND, LOG_BAND])}))
    assert codes(found) == ["feed_quiet"]
    busy = LOG_BAND | {"lines": 300}
    assert selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": chat_stat([CHAT_BAND, busy])})) == []
    # without a kept band the chat region is no feed
    assert selfcheck.feed_quiet(hl_of(), ev_of({"a.mp4": chat_stat([CHAT_BAND])})) == []


def test_feed_state_reads_a_chat_region_with_a_kept_band() -> None:
    tagged = {"settings": {"ocr": {"tags": ["pl"]}}}
    hl = {"style_base": "gaming"}

    def state(bands: Any) -> str:
        region = {"label": "chat", "lines": 9000, "bands": bands}
        ev = {"stats": {"ocr": {"a.mp4": {"feed_regions": {"r": region}}}}, **tagged}
        return selfcheck.feed_state(ev, hl)

    assert state([CHAT_BAND, LOG_BAND]) == "read"
    assert state([CHAT_BAND]) == "not_read"
    assert state(None) == "not_read"  # an older file without bands


def test_feed_state_from_the_recorded_analysis() -> None:
    feed = {"stats": {"ocr": {"a.mp4": {"feed_regions": {"r": {"label": "feed", "lines": 40}}}}}}
    tagged = {"settings": {"ocr": {"tags": ["pl"]}}}
    hl = {"style_base": "gaming"}
    assert selfcheck.feed_state(None, hl) == "" and selfcheck.feed_state({}, hl) == ""
    assert selfcheck.feed_state(feed, hl) == "no_tags"
    assert selfcheck.feed_state({**feed, **tagged}, hl) == "read"
    empty = {"stats": {"ocr": {"a.mp4": {"feed_regions": {}}}}, **tagged}
    assert selfcheck.feed_state(empty, hl) == "not_read"
    quiet = {**hl, "settings": {"self_checks": [{"code": "feed_quiet"}]}}
    assert selfcheck.feed_state({**feed, **tagged}, quiet) == "not_read"
    nokills = {**hl, "settings": {"self_checks": [{"code": "feed_no_kills"}]}}
    assert selfcheck.feed_state({**feed, **tagged}, nokills) == "not_read"
    assert selfcheck.feed_state({**feed, **tagged}, {"style_base": "funny"}) == "read"
    # a gameplay project re-ranked to another style keeps its feed
    assert selfcheck.feed_state({**feed, **tagged}, {"style_base": "commentary"}) == "read"
    assert selfcheck.feed_state(tagged, {"style_base": "sport"}) == "none"  # no feed, no kills
    assert selfcheck.feed_state({**feed, **tagged}, None) == "none"


# --------------------------------------------------------------------------- feed_no_kills
SRC = "D:/v/a.mp4"


def banners(n: int, region: str = "big") -> list[dict[str, Any]]:
    return [
        {
            "kind": "ocr",
            "type": "banner",
            "label": x,
            "source": SRC,
            "details": {"region": region},
        }
        for x in ["ROUND WON", "VICTORY"] * (n // 2)
    ]


def rows(n: int, kind: str = "kill", region: str = "r0") -> list[dict[str, Any]]:
    return [
        {"kind": "ocr", "type": kind, "label": "x", "source": SRC, "details": {"region": region}}
    ] * n


def no_kills(stats: dict[str, Any], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return selfcheck.feed_no_kills(hl_of(), ev_of(stats, events))


def test_feed_no_kills_fires_on_a_talky_feed_without_kills_in_a_game_with_kills() -> None:
    found = no_kills({"a.mp4": stat(300, 1.0)}, banners(6))
    assert codes(found) == ["feed_no_kills"] and found[0]["files"] == [SRC]
    assert "a.mp4: region 'r0' 300 lines, 0 kills in 1.0 h of gameplay" in found[0]["message"]
    assert "kill_words" in found[0]["hint"]
    assert codes(selfcheck.run(hl_of(), ev_of({"a.mp4": stat(300, 1.0)}, banners(6)))) == [
        "feed_no_kills"
    ]


def test_feed_no_kills_counts_kills_and_crashes_but_not_notices_multikills_or_popups() -> None:
    stats = {"a.mp4": stat(300, 1.0)}
    assert no_kills(stats, banners(6) + rows(5)) == []
    assert no_kills(stats, banners(6) + rows(3) + rows(2, "crash")) == []
    for kind in ("notice", "multikill", "assist"):
        assert codes(no_kills(stats, banners(6) + rows(5, kind))) == ["feed_no_kills"]
    popups = [{**r, "details": {"region": "r0", "entry": "popup"}} for r in rows(5)]
    assert codes(no_kills(stats, banners(6) + popups)) == ["feed_no_kills"]
    assert codes(no_kills(stats, banners(6) + rows(4))) == ["feed_no_kills"]


def test_feed_no_kills_needs_kill_game_evidence() -> None:
    stats = {"a.mp4": stat(300, 1.0)}
    assert no_kills(stats, []) == []
    assert no_kills(stats, banners(4)) == []
    assert no_kills(stats, vlm_kills(selfcheck.KILLS_MIN_VLM_MENTIONS - 1)) == []
    told = vlm_kills(selfcheck.KILLS_MIN_VLM_MENTIONS)
    assert codes(no_kills(stats, told)) == ["feed_no_kills"]


def test_feed_no_kills_skips_short_gameplay_and_chat_regions() -> None:
    assert no_kills({"a.mp4": stat(300, 0.4)}, banners(6)) == []
    assert no_kills({"a.mp4": stat(300, 1.0, frames=100, menu=60)}, banners(6)) == []  # 0.4 h
    chat = {
        "a.mp4": {
            **stat(300, 1.0),
            "feed_regions": {"r0": {"label": "chat", "lines": 300, "hours": 1.0}},
        }
    }
    assert no_kills(chat, banners(6)) == []


def test_a_slow_region_gets_feed_quiet_only() -> None:
    slow = ev_of({"a.mp4": stat(22, 1.0)}, banners(6))
    assert codes(selfcheck.feed_quiet(hl_of(), slow)) == ["feed_quiet"]
    assert selfcheck.feed_no_kills(hl_of(), slow) == []
    talky = ev_of({"a.mp4": stat(300, 1.0)}, banners(6))
    assert selfcheck.feed_quiet(hl_of(), talky) == []
    assert codes(selfcheck.run(hl_of(), slow)) == ["feed_quiet"]


def test_feed_no_kills_counts_the_kills_of_all_feed_regions_of_the_source() -> None:
    def regions(second: int) -> dict[str, Any]:
        return {
            "a.mp4": {
                "frames": 100,
                "menu_frames": 0,
                "feed_regions": {
                    "r0": {"label": "feed", "lines": 300, "hours": 1.0},
                    "r1": {"label": "feed", "lines": second, "hours": 1.0},
                },
            }
        }

    assert no_kills(regions(300), banners(6) + rows(6, region="r1")) == []
    both = no_kills(regions(300), banners(6))
    assert codes(both) == ["feed_no_kills"]
    assert "region 'r0'" in both[0]["message"] and "region 'r1'" in both[0]["message"]
    one = no_kills(regions(20), banners(6))  # r1 is slow: feed_quiet's, not named here
    assert "region 'r0'" in one[0]["message"] and "region 'r1'" not in one[0]["message"]


def test_feed_no_kills_of_same_named_sources_uses_their_own_stats_key(home) -> None:
    from cutpoint.events.menu_spans import ocr_stats_key  # noqa: PLC0415

    x, y = "D:/x/rec.mp4", "D:/y/rec.mp4"
    kx, ky = ocr_stats_key(x, [x, y]), ocr_stats_key(y, [x, y])
    told = vlm_kills(selfcheck.KILLS_MIN_VLM_MENTIONS, x)
    ev = {**ev_of({kx: stat(300, 1.0), ky: stat(300, 1.0)}, told), "sources": [x, y]}
    found = selfcheck.feed_no_kills(hl_of(sources=[{"path": x}, {"path": y}]), ev)
    assert codes(found) == ["feed_no_kills"] and found[0]["files"] == [x]
    assert "rec.mp4: region" in found[0]["message"] and "~" not in found[0]["message"]


def test_feed_no_kills_skips_other_styles_and_older_files() -> None:
    assert (
        selfcheck.feed_no_kills(
            hl_of(style="sport", style_base="sport"), ev_of({"a.mp4": stat(300, 1.0)}, banners(6))
        )
        == []
    )
    older = {"a.mp4": {"frames": 100, "menu_frames": 0}}
    assert no_kills(older, banners(6)) == []


def test_feed_state_not_read_when_the_feed_parsed_no_kills_but_the_vision_model_saw_many() -> None:
    region = {"label": "feed", "lines": 40}
    stats = {"a.mp4": {"feed_regions": {"r": region}}}
    hl = {"style_base": "gaming"}

    def vlm(n: int) -> list[dict[str, Any]]:
        return [{"kind": "vlm", "description": "He killed a player"} for _ in range(n)]

    many = selfcheck.KILLS_MIN_VLM_MENTIONS
    assert selfcheck.feed_state(ev_of(stats, vlm(many)), hl) == "not_read"
    assert selfcheck.feed_state(ev_of(stats, vlm(many - 1)), hl) == "read"
    assert selfcheck.feed_state(ev_of(stats, [kill(), *vlm(many * 3)]), hl) == "read"
    assert selfcheck.feed_state(ev_of(stats, vlm(many), tags=None), hl) == "no_tags"
