"""The player's own popup (#1534): a HUD region labelled ``player_popup`` whose kill lines are the
player's kills, paired with the kill feed's; the labeller's frames and second look, the vision
HUD map's popup kind, the self-checks and the one-time re-label of discovered presets.

Every frame, line, name and model reply is invented; the vision model is a fake (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

import ocr_menus_helpers as menus
from cutpoint import cache, jsonout, progress, selfcheck
from cutpoint.events import discover, feed_labels, hud_map
from cutpoint.events.discover import apply_labels
from cutpoint.events.killfeed import OcrParams, _raw_region_keys
from cutpoint.events.ocr_read import FrameRec, OcrInterpretation, pair_popup_kills
from cutpoint.events.regions import Region, preset_from_dict
from cutpoint.events.report import normalize
from ocr_helpers import box as _box
from ocr_helpers import quad

POPUP = Region("popup", 660, 760, 600, 160, "player_popup", gate="read", every=1)
FEED = Region("feed", 1500, 100, 380, 160, "feed", gate="read", every=1)


# --------------------------------------------------------------------------- reading the popup


def _interpret(
    frames: dict[float, dict[str, list[str]]],
    regions: tuple[Region, ...] = (POPUP,),
    feed: dict[str, Any] | None = None,
    tags: tuple[str, ...] = (),
    preset_tags: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Events of invented OCR reads at 1 frame a second: ``frames`` maps a time to the lines
    each region reads then, one row per line. ``tags``: the run's player tags,
    ``preset_tags``: those the preset lists."""
    data = {
        "game": "zonewar",
        "regions": [],
        **({"feed": feed} if feed else {}),
        **({"player_tags": list(preset_tags)} if preset_tags else {}),
    }
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="zonewar", fps=1.0, player_tags=tags),
        preset_from_dict(data, None),
        regions,
        (1920, 1080),
        {},
    )
    for n in range(int(max(frames)) + 1):
        recs = {}
        for r in regions:
            lines = frames.get(float(n), {}).get(r.name, [])
            items = [(quad(0, 40 * i, 300, 20), line, 0.95) for i, line in enumerate(lines)]
            recs[r.name] = {"g": "read", "items": items}
        interp.add(FrameRec(n=n, t=float(n), regions=recs))
    return interp.finish()


def test_a_popup_kill_line_is_a_kill_of_the_player() -> None:
    frames = {t: {"popup": ["Unit destroyed +12"]} for t in (10.0, 11.0)}
    frames |= {12.0: {"popup": ["Unit destroyed +12 (x2)"]}}  # a counter grows: no second kill
    frames |= {t: {"popup": ["Direct hit +3"]} for t in (30.0, 31.0)}
    frames |= {t: {"popup": ["Assist +4"]} for t in (50.0, 51.0)}
    events = _interpret(frames)
    kills = [e for e in events if e["type"] == "kill"]
    assert len(kills) == 1
    (k,) = kills
    assert (k["player"], k["player_kill"], k["player_death"], k["entry"]) == (
        True,
        True,
        False,
        "popup",
    )
    assert [e["type"] for e in events if e["t"] >= 30] == ["notice", "assist"]
    assert next(e for e in events if e["type"] == "assist")["player"] is True
    # events.json names it a popup line, not a feed row of two names
    assert normalize("rec.mp4", k)["description"].startswith("player popup: Unit destroyed")


def test_the_preset_kill_words_read_the_popup_too() -> None:
    frames = {t: {"popup": ["Crate cracked +5"]} for t in (5.0, 6.0)}
    assert [e["type"] for e in _interpret(frames)] == ["notice"]
    words = {"cracked": "kill"}
    assert [e["type"] for e in _interpret(frames, feed={"kill_words": words})] == ["kill"]


def test_a_popup_line_naming_the_killer_is_no_kill_of_the_player() -> None:
    """#1576: "Foe downed by Kestrel" says the player was killed; it is a notice. Plain and
    counter lines, "by" with no name, and an assist still read as before."""
    feed = {"kill_words": {"downed": "kill"}}
    both = (10.0, 11.0)
    for line, types in [
        ("Foe downed by Kestrel", []),
        ("Foe DOWNED BY [AB] Kestrel", []),
        ("Foe downed", ["kill"]),
        ("Foe downed (x2)", ["kill"]),
        ("Foe downed by +12", ["kill"]),
        ("Foe downed by (x2)", ["kill"]),
        ("Assist by Kestrel", ["assist"]),
        ("Foe KILLED BY", []),
        ("Foe eliminated by: Kestrel", []),
        ("Foe killed by - Kestrel", []),
        ("Foe killed by\u2013Kestrel", []),
        ("Foe destroyed byKestrel", []),
        ("Foe destroyed by -AB- Kestrel", []),
        ("Foe destroyed by (AB) Kestrel", []),
        ("Foe destroyed by \u00abAB\u00bb Kestrel", []),
        ("Foe destroyed by headshot", []),
        ("Foe KILLED BY:", []),
        ("Foe KILLED BY...", []),
        ("Foe KILLED BY 2Fast", []),
        ("Foe KILLED BY 1337Pwner", []),
        ("Foe KILLED BY x7Ghost", []),
        ("Foe KILLED BY x2Kestrel", []),
        ("Foe KILLED BY HEADSHOT", []),
        # points or a count keep it the player's kill (Q146)
        ("Enemy killed by headshot +150", ["kill"]),
        ("Enemy KILLED BY HEADSHOT + 150", ["kill"]),
        ("Foe downed by Kestrel (x2)", ["kill"]),
        ("Foe downed by Kestrel x2", ["kill"]),
        ("Foe DOWNED BY [AB] Kestrel +5", ["kill"]),
        ("ENEMY KILLED BY HEADSHOT (X2)", ["kill"]),
        ("ENEMY KILLED BY HEADSHOT X2", ["kill"]),
        ("Foe downed by Kestrel X 2", ["kill"]),
        ("Foe downed by Kestrel \u00d72", ["kill"]),
        ("Enemy killed by headshot +  150", ["kill"]),
        ("Foe destroyed by 1,500", ["kill"]),
        ("Foe destroyed by +12", ["kill"]),
        ("Foe destroyed by 12", ["kill"]),
        ("Foe destroyed by ( x2 )", ["kill"]),
        ("Foe destroyed bystander +5", ["kill"]),
    ]:
        frames = {t: {"popup": [line]} for t in both}
        got = [e["type"] for e in _interpret(frames, feed=feed)]
        # [] stands for "no kill or assist" (a notice, or a banner when a phrase knows it)
        assert (got == types) if types else not {"kill", "assist"} & set(got), line


def test_a_killed_by_card_split_over_two_rows_is_no_kill() -> None:
    frames = {t: {"popup": ["KILLED BY", "Kestrel"]} for t in (10.0, 11.0)}
    events = _interpret(frames)
    assert "kill" not in [e["type"] for e in events]


def test_a_notice_region_reads_no_kill_from_the_same_lines() -> None:
    notice = Region("popup", 660, 760, 600, 160, "notice", gate="read", every=1)
    frames = {t: {"popup": ["Unit destroyed +12"]} for t in (10.0, 11.0)}
    assert "kill" not in [e["type"] for e in _interpret(frames, (notice,))]


def test_a_popup_kill_credits_the_feed_kill_it_shows() -> None:
    """The feed reads the kill with names but no tag matches; the popup says it was the
    player's: one kill, the feed's, credited by the popup."""
    frames = {t: {"feed": ["Alder destroyed Boxer"]} for t in (20.0, 21.0, 22.0)}
    frames |= {t: frames.get(t, {}) | {"popup": ["Unit destroyed +12"]} for t in (21.0, 22.0)}
    kills = [e for e in _interpret(frames, (FEED, POPUP)) if e["type"] == "kill"]
    assert len(kills) == 1
    assert (kills[0]["killer"], kills[0]["victim"]) == ("Alder", "Boxer")
    assert kills[0]["player_kill"] is True and kills[0]["credit"] == "popup"


def _kill(t: float, entry: str | None = None, **flags: Any) -> dict[str, Any]:
    names = {} if entry == "popup" else {"killer": f"k{t:g}", "victim": f"v{t:g}"}
    return {"t": t, "end": t + 2, "type": "kill", "entry": entry, **names, **flags}


def test_popup_kills_pair_one_to_one_with_the_nearest_feed_kill() -> None:
    feed = [_kill(10.0), _kill(14.0), _kill(40.0, player_kill=True)]
    pops = [_kill(13.0, "popup", player_kill=True), _kill(15.0, "popup", player_kill=True)]
    lone = _kill(90.0, "popup", player_kill=True)  # no feed kill near: stays its own kill
    out = pair_popup_kills([*feed, *pops, lone])
    assert [e["t"] for e in out] == [10.0, 14.0, 40.0, 90.0]
    # 14 takes the popup at 13 or 15 (nearest first), 10 the other: both credited
    assert [bool(e.get("player_kill")) for e in out] == [True, True, True, True]
    assert [e.get("credit") for e in out[:3]] == ["popup", "popup", None]


def test_a_popup_kill_prefers_the_feed_kill_already_the_players() -> None:
    """Someone else's kill is nearer the popup than the player's own (credited by a tag):
    the popup is that one, so the player has one kill, not two."""
    other, own = _kill(10.2), _kill(12.5, player=True, player_kill=True)
    out = pair_popup_kills([other, own, _kill(10.0, "popup", player=True, player_kill=True)])
    assert [e["t"] for e in out] == [10.2, 12.5]
    assert [bool(e.get("player_kill")) for e in out] == [False, True]
    assert own.get("credit") is None


def test_a_popup_kill_next_to_a_death_of_the_player_is_dropped() -> None:
    death = _kill(30.0, player_death=True)
    pop = _kill(32.0, "popup", player_kill=True)
    other = _kill(31.0)  # another player's kill: not credited to the player by the death
    out = pair_popup_kills([death, other, pop])
    assert out == [death, other] and not other.get("player_kill")


# ------------------------------------------------ player tags: whose kill the feed shows (#1575)

TAGS = ("Alder",)


def _popup(t: float) -> dict[str, Any]:
    return _kill(t, "popup", player=True, player_kill=True)


def test_with_tags_another_players_feed_kill_takes_no_popup_credit() -> None:
    """The feed reads a kill by a named player who is not the player: the popup is the
    player's own kill, a second one, and the feed kill stays another player's."""
    other = _kill(10.2)
    out = pair_popup_kills([other, _popup(10.0)], TAGS)
    assert [(e["t"], e.get("entry")) for e in out] == [(10.2, None), (10.0, "popup")]
    assert not other.get("player_kill") and "credit" not in other


def test_with_tags_a_feed_kill_of_the_player_pairs_with_the_popup() -> None:
    own = _kill(10.2, player=True, player_kill=True)
    out = pair_popup_kills([own, _popup(10.0)], TAGS)
    assert out == [own] and own.get("credit") is None


@pytest.mark.parametrize("killer", ["", "--", " ! ", None], ids=repr)
def test_with_tags_a_feed_kill_with_an_unreadable_killer_pairs(killer: str | None) -> None:
    """No letter or digit (or no name at all): it may well be the player's own."""
    feed = _kill(10.2)
    if killer is None:
        del feed["killer"]
    else:
        feed["killer"] = killer
    out = pair_popup_kills([feed, _popup(10.0)], TAGS)
    assert out == [feed] and feed["player_kill"] is True and feed["credit"] == "popup"


def test_without_tags_another_players_feed_kill_pairs_with_the_popup() -> None:
    for call in (lambda ev: pair_popup_kills(ev), lambda ev: pair_popup_kills(ev, ())):
        other = _kill(10.2)
        out = call([other, _popup(10.0)])
        assert out == [other] and other["player_kill"] is True and other["credit"] == "popup"


def test_with_tags_the_players_kill_pairs_even_when_another_is_nearer() -> None:
    other, own = _kill(10.1), _kill(12.5, player=True, player_kill=True)
    out = pair_popup_kills([other, own, _popup(10.0)], TAGS)
    assert [e["t"] for e in out] == [10.1, 12.5]
    assert not other.get("player_kill") and own["player_kill"] is True


def test_with_tags_deaths_still_take_no_popup() -> None:
    death = _kill(10.2, player_death=True)
    other = _kill(40.2, killer="")
    # a popup next to a death is dropped; a feed death is never a popup's kill
    assert pair_popup_kills([death, _popup(10.0)], TAGS) == [death]
    stray = _kill(70.0, player_death=True, killer="")
    out = pair_popup_kills([other, stray, _popup(70.5)], TAGS)
    assert [e["t"] for e in out] == [40.2, 70.0]


_OTHERS_KILL = {t: {"feed": ["Boxer destroyed Wren"]} for t in (20.0, 21.0, 22.0)}
_OTHERS_KILL |= {t: _OTHERS_KILL[t] | {"popup": ["Unit destroyed +12"]} for t in (21.0, 22.0)}


@pytest.mark.parametrize(
    ("args", "kills"),
    [
        ({}, 1),
        ({"tags": ("Alder",)}, 2),
        ({"preset_tags": ("Alder",)}, 2),
    ],
    ids=["no tags", "tags of the run", "tags of the preset"],
)
def test_the_interpreter_gives_the_pairing_its_player_tags(
    args: dict[str, Any], kills: int
) -> None:
    """Whatever the source of the tags, another player's feed kill beside the popup is not
    taken for the popup's kill: the popup stays one of its own."""
    evs = [e for e in _interpret(_OTHERS_KILL, (FEED, POPUP), **args) if e["type"] == "kill"]
    assert len(evs) == kills
    if kills == 2:
        feed = [e for e in evs if e.get("entry") != "popup"]
        assert [(e["killer"], e["victim"], e["player_kill"]) for e in feed] == [
            ("Boxer", "Wren", False)
        ]


def test_the_interpreter_pairs_the_popup_with_the_feed_kill_of_a_tagged_player() -> None:
    frames = {t: {"feed": ["Alder destroyed Boxer"]} for t in (20.0, 21.0, 22.0)}
    frames |= {t: frames[t] | {"popup": ["Unit destroyed +12"]} for t in (21.0, 22.0)}
    kills = [e for e in _interpret(frames, (FEED, POPUP), tags=TAGS) if e["type"] == "kill"]
    assert len(kills) == 1 and kills[0]["player_kill"] is True


def test_raw_reads_of_a_notice_region_serve_its_popup_label() -> None:
    notice = Region(POPUP.name, POPUP.x, POPUP.y, POPUP.w, POPUP.h, "notice", gate="read")
    assert _raw_region_keys([POPUP]) == _raw_region_keys([notice])


# --------------------------------------------------------------------------- discovery labels


def _prop(name: str, kind: str, x: int, y: int, w: int = 600, h: int = 160) -> dict[str, Any]:
    return {"name": name, "kind": kind, "score": 1.0, "x": x, "y": y, "w": w, "h": h}


def test_labels_make_player_popup_regions() -> None:
    proposals = [
        _prop("notice", "notice", 660, 760),
        _prop("feed", "feed", 1500, 100),
        _prop("popup", "popup", 40, 500, 300, 120),
        _prop("extra_notice", "notice", 660, 600),
    ]
    regions = [
        Region(p["name"], p["x"], p["y"], p["w"], p["h"], p["kind"], gate="det", every=1)
        for p in proposals[:2]
    ]
    extra = [{"name": "extra_notice", "kind": "notice", "origin": "outside"}]
    labels = {n: {"label": "player_popup", "model": "m"} for n in ("notice", "popup")}
    labels["extra_notice"] = {"label": "player_popup", "model": "m"}
    out, extra_out = apply_labels(proposals, labels, regions, extra)
    by = {r.name: r for r in out}
    assert (by["notice"].kind, by["notice"].every) == ("player_popup", 3)
    assert by["feed"].kind == "feed"  # unlabelled: as the rules made it
    # a score popup the rules do not read gets a region, padded
    assert (by["popup"].kind, by["popup"].x, by["popup"].every) == ("player_popup", 28, 3)
    assert extra_out == [extra[0] | {"kind": "player_popup"}]
    # a feed the model calls the player's popup is read as one, not as a feed
    labels = {"feed": {"label": "player_popup", "model": "m"}}
    out, _ = apply_labels(proposals, labels, regions, [])
    assert {r.name: r.kind for r in out}["feed"] == "player_popup"


def test_score_popups_are_asked_about_now() -> None:
    proposals = [_prop("popup", "popup", 40, 500), _prop("readout", "readout", 40, 900)]
    assert [p["name"] for p in feed_labels.candidates(proposals)] == ["popup"]
    assert "- player_popup:" in feed_labels._PROMPT
    assert "player_popup" in feed_labels.SCHEMA["properties"]["label"]["enum"]


def _frame(n: int, lines: list[str]) -> dict[str, Any]:
    return {
        "id": f"rec.mp4@{n}",
        "source": "rec.mp4",
        "t": float(n),
        "frame": f"f{n:03d}.jpg",
        "boxes": [_box(text, 700, 780 + 40 * i, 400, 28) for i, text in enumerate(lines)],
    }


def _write(folder: Path, frames: list[dict[str, Any]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    img = np.full((720, 1280, 3), 40, np.uint8)
    for f in frames:
        cv2.imwrite(str(folder / f["frame"]), img)


# busy frames (three lines) repeat one text; quiet frames show the popup's lines one at a time
BUSY = [_frame(n, ["Crew ready", "Sector B", "Hold"]) for n in range(12)]
QUIET = [_frame(20 + n, [f"Hit +{n}"]) for n in range(8)]
POP = _prop("popup", "notice", 660, 760)


def test_the_frames_shown_differ_in_their_lines() -> None:
    picked = feed_labels.pick_frames(BUSY + QUIET, POP)
    # one busy frame stands for the twelve that read the same; the rest are the popup's lines
    assert sum(f in BUSY for f in picked) == 1 and len(picked) == feed_labels.CROPS
    other = feed_labels.pick_frames(BUSY + QUIET, POP, skip={str(f["id"]) for f in picked})
    assert other and not {f["id"] for f in other} & {f["id"] for f in picked}


def _label(tmp_path: Path, answers: list[str]) -> tuple[dict[str, Any], int]:
    frames = BUSY + QUIET
    _write(tmp_path / "frames", frames)
    asked: list[int] = []

    def ask(*_a: Any) -> dict[str, Any] | None:
        asked.append(1)
        return {"text_in_box": "", "label": answers[len(asked) - 1]}

    out = feed_labels.label_proposals([POP], frames, tmp_path / "frames", ask, "m")
    return out, len(asked)


@pytest.mark.parametrize(
    ("answers", "label", "calls"),
    [
        (["player_popup", "player_popup"], "player_popup", 2),
        (["kill_feed", "player_popup"], None, 2),  # the crops flipped it: the rules decide
        (["chat"], "chat", 1),  # no second look
    ],
)
def test_a_label_that_decides_the_reading_is_asked_twice(
    tmp_path: Path, answers: list[str], label: str | None, calls: int
) -> None:
    out, n = _label(tmp_path, answers)
    assert n == calls
    assert (out["popup"]["label"] if out else None) == label


# --------------------------------------------------------------------------- the vision HUD map


def _el(kind: str, rect: tuple[int, int, int, int]) -> dict[str, Any]:
    return {"kind": kind, "box": list(rect), "rect": list(rect), "seen": 2, "confirmed": True}


def _xywh(rect: tuple[int, int, int, int]) -> dict[str, int]:
    return dict(zip(("x", "y", "w", "h"), rect, strict=True))


def test_the_map_names_the_popup_and_no_kill_feed_takes_it() -> None:
    rect = (660, 760, 600, 160)
    hud = {"model": "m", "elements": [_el("kill_feed", rect), _el("player_popup", rect)]}
    proposals = [_prop("notice", "notice", *rect[:2])]
    labels, regions, _ = hud_map.settle(hud, proposals, {"notice"})
    assert labels["notice"]["label"] == "player_popup"
    # the kill feed lay on the popup only: no label and no feed region over the popup
    assert regions == []
    # an installed preset's popup region is no place for a kill feed either (top-up)
    data = {
        "game": "zonewar",
        "regions": [{"name": "popup", **_xywh(rect), "kind": "player_popup"}],
    }
    topped, changes = hud_map.top_up(data, {"model": "m", "elements": [_el("kill_feed", rect)]}, [])
    assert [r["kind"] for r in topped["regions"]] == ["player_popup"]
    assert changes == {"added": [], "replaced": [], "relabelled": []}
    # a popup on no proposal makes no region
    labels, regions, _ = hud_map.settle(
        {"model": "m", "elements": [_el("player_popup", rect)]}, [], set()
    )
    assert labels == {} and regions == []


# a popup on a small picture's discovery (#1571): invented rectangles


def _settle(
    elements: list[dict[str, Any]], proposals: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, str]], list[Region]]:
    hud = {"model": "m", "elements": elements}
    labels, regions, _ = hud_map.settle(hud, proposals, {p["name"] for p in proposals})
    return labels, regions


def test_a_popup_on_only_a_banner_proposal_labels_that_banner() -> None:
    box = (0, 0, 100, 100)
    proposals = [
        _prop("band", "banner", 0, 0, 100, 80),  # IoU 0.8
        _prop("far_notice", "notice", 0, 70, 100, 100),  # IoU 0.18: below MATCH_IOU
    ]
    labels, regions = _settle([_el("player_popup", box)], proposals)
    assert labels["band"]["label"] == "player_popup"
    assert "far_notice" not in labels
    assert regions == []


def test_a_popup_prefers_a_notice_over_a_banner_that_fits_better() -> None:
    box = (0, 0, 100, 100)
    proposals = [
        _prop("note", "notice", 0, 0, 100, 62),  # IoU 0.62
        _prop("band", "banner", 0, 0, 100, 75),  # IoU 0.75
    ]
    labels, _ = _settle([_el("player_popup", box)], proposals)
    assert labels["note"]["label"] == "player_popup"
    assert "band" not in labels


def test_an_element_on_the_popup_proposal_keeps_its_label_and_makes_no_region() -> None:
    box = (0, 0, 100, 100)
    proposals = [_prop("note", "notice", *box)]
    elements = [_el("player_popup", box), _el("objective_banner", box)]
    labels, regions = _settle(elements, proposals)
    assert labels["note"]["label"] == "player_popup"
    assert regions == []


def test_a_banner_element_elsewhere_is_still_labelled_when_a_popup_exists() -> None:
    proposals = [
        _prop("note", "notice", 0, 0, 100, 100),
        _prop("band", "banner", 500, 500, 100, 100),
    ]
    elements = [
        _el("player_popup", (0, 0, 100, 100)),
        _el("objective_banner", (500, 500, 100, 100)),
    ]
    labels, _ = _settle(elements, proposals)
    assert labels["note"]["label"] == "player_popup"
    assert labels["band"]["label"] == "banner"


def test_a_banner_region_the_map_calls_the_popup_is_a_popup_region() -> None:
    proposals = [_prop("a", "banner", 0, 0, 100, 40), _prop("b", "banner", 0, 200, 100, 40)]
    regions = [
        Region(p["name"], p["x"], p["y"], p["w"], p["h"], "banner", gate="det", every=1)
        for p in proposals
    ]
    labels = {
        "a": {"label": "player_popup", "model": "m"},
        "b": {"label": "banner", "model": "m"},
    }
    out, _ = apply_labels(proposals, labels, regions, [])
    by = {r.name: r for r in out}
    assert (by["a"].kind, by["a"].every) == ("player_popup", 3)
    assert by["b"].kind == "banner"


def test_two_popups_and_a_banner_on_a_letterbox_picture_make_two_popup_regions() -> None:
    proposals = [
        _prop("feed", "feed", 1076, 528, 200, 60),
        _prop("banner", "banner", 900, 420, 120, 32),
        _prop("banner2", "banner", 900, 404, 120, 16),
        _prop("notice", "notice", 916, 452, 96, 40),
        _prop("notice2", "notice", 884, 636, 176, 48),
    ]
    elements = [
        _el("kill_feed", (1072, 520, 210, 72)),
        _el("player_popup", (895, 408, 130, 53)),
        _el("player_popup", (920, 441, 79, 48)),
        _el("objective_banner", (907, 439, 105, 50)),
    ]
    labels, new = _settle(elements, proposals)
    regions = [
        Region(
            p["name"],
            p["x"],
            p["y"],
            p["w"],
            p["h"],
            p["kind"],
            gate="det",
            every=1 if p["kind"] == "feed" else 3,
        )
        for p in proposals
    ]
    out, _ = apply_labels(proposals, labels, regions, [])
    popups = sorted(r.name for r in out if r.kind == "player_popup")
    assert popups == ["banner", "notice"]
    # the feed proposal lies in the map's kill feed: read as the map's feed region (#1706)
    assert "feed" not in {r.name for r in out} and labels["feed"]["into"] == "vision_feed"
    assert [(r.name, r.kind) for r in new] == [("vision_feed", "feed")]


def test_the_map_confirms_a_popup_by_its_brief_lines() -> None:
    frames = [
        {
            "id": f"rec.mp4@{n}",
            "source": "rec.mp4",
            "burst": n // 4,
            "k": n % 4,
            "boxes": [_box(f"Unit destroyed +{n}", 700, 800, 400, 28)] if n % 4 == 0 else [],
        }
        for n in range(40)
    ]
    g = {"kind": "player_popup", "box": (660, 760, 600, 160), "frames": {0, 1}, "hints": []}
    rec = hud_map.judge(g, frames, 2)
    assert rec["confirmed"] and rec["kind"] == "player_popup"
    assert "player_popup" in hud_map.KINDS and "- player_popup:" in hud_map.prompt()


# --------------------------------------------------------------------------- self-checks


def _ev(events: list[dict[str, Any]], stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "settings": {"ocr": {"tags": ["me"]}},
        "sources": ["D:/v/a.mp4"],
        "stats": {"ocr": stats},
        "events": events,
    }


HL = {"style": "gaming", "style_base": "gaming", "sources": [{"path": "D:/v/a.mp4"}]}
POPUP_KILL = {
    "kind": "ocr",
    "type": "kill",
    "source": "D:/v/a.mp4",
    "details": {"region": "popup", "entry": "popup", "player_kill": True},
}
VLM = [{"kind": "vlm", "source": "D:/v/a.mp4", "description": "The player kills an enemy."}] * 30
CALM = [{"kind": "vlm", "source": "D:/v/a.mp4", "description": "The player drives."}] * 5


def test_a_source_whose_popup_reads_kills_needs_no_feed() -> None:
    none = {"a.mp4": {"frames": 100, "menu_frames": 0, "feed_regions": {}}}
    assert [f["code"] for f in selfcheck.feed_missing(HL, _ev(VLM, none))] == ["feed_missing"]
    assert selfcheck.feed_missing(HL, _ev([*VLM, POPUP_KILL], none)) == []
    assert selfcheck.kills_uncredited(HL, _ev([POPUP_KILL] * 5, none)) == []


def test_popup_kills_are_kill_game_evidence_for_a_quiet_feed() -> None:
    quiet = {
        "a.mp4": {
            "frames": 100,
            "menu_frames": 0,
            "feed_regions": {"feed": {"label": "feed", "lines": 0, "hours": 1.0}},
        }
    }
    assert selfcheck.feed_quiet(HL, _ev(CALM, quiet)) == []
    got = selfcheck.feed_quiet(HL, _ev(CALM + [POPUP_KILL] * 5, quiet))
    assert [f["code"] for f in got] == ["feed_quiet"]


# --------------------------------------------------------------------------- the re-label


class _Mapper:
    model = "ollama@localhost:11434:m"

    def __init__(
        self, usable: bool = True, ready: str | None = None, load_timed_out: bool = False
    ) -> None:
        self._usable, self._ready, self.released = usable, ready, 0
        self.load_timed_out = load_timed_out

    def usable(self, *, top_up: bool = False) -> bool:
        return self._usable

    def ready(self) -> str | None:
        return self._ready

    def release(self) -> None:
        self.released += 1


OLD_REGION = {"name": "notice", "x": 660, "y": 760, "w": 600, "h": 160, "kind": "feed"}


def _installed(folder: Path, **disc: Any) -> Path:
    data = {
        "game": "zonewar",
        "source": "discovered",
        "player_tags": ["Kip"],
        "feed": {"kill_words": {"cracked": "kill"}, "row_notices": True},
        "regions": [OLD_REGION | {"label": "kill_feed"}],
        "discovery": {"params": {}, **disc},
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "zonewar.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    mapper: Any,
    labelled: bool = True,
    incomplete: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``pipeline._discover`` over one source of "zonewar" with a labeler; the discovery is
    stubbed (labelled: the model answered; ``incomplete``: the steps a vision timeout cut
    short)."""
    from cutpoint.events import pipeline  # noqa: PLC0415

    ran: list[dict[str, Any]] = []

    def fake(srcs: Any, out: Path, game: str, params: Any, on_frame: Any = None, **kw: Any):
        ran.append(kw)
        if on_frame is not None:
            on_frame(1, 1)
        region = OLD_REGION | {"kind": "player_popup", "every": 3, "label": "player_popup"}
        disc: dict[str, Any] = (
            {"label_v": feed_labels.LABEL_VERSION, "hud_map": {}} if labelled else {}
        )
        if incomplete:
            disc["vision_incomplete"] = incomplete
        return {
            "game": game,
            "source": "discovered",
            "regions": [region],
            "feed": {"newest": "top"},
            "discovery": disc | {"proposals": [], "frames": ["x"]},
        }

    monkeypatch.setattr(discover, "discover_regions", fake)
    src = SimpleNamespace(path=Path("/synthetic/footage/session.mp4"))
    stats = pipeline._discover(
        home / "proj",
        [src],
        OcrParams(game="zonewar"),
        None,
        1,
        "user",
        labeler=lambda *_a: {},
        hud_mapper=mapper,
    )
    return stats, ran


def test_a_preset_labelled_by_an_older_version_is_labelled_again_once(
    home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), label_v=2)
    old = path.read_text(encoding="utf-8")
    shown: list[str] = []
    monkeypatch.setattr(
        progress, "update", lambda *a, detail="", **_k: shown.append(detail or a[-1])
    )
    with jsonout.run("analyze") as res:
        stats, ran = _run(home, monkeypatch, _Mapper())
    assert len(ran) == 1 and "covered" not in ran[0] and "labeler" in ran[0]
    assert "discovering HUD: 1/1 frames" in shown  # no "first run for" the game
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [r["kind"] for r in data["regions"]] == ["player_popup"]
    assert data["discovery"]["label_v"] == feed_labels.LABEL_VERSION
    assert "proposals" not in data["discovery"]  # installed as discovery installs
    # what the user set stays: tags, own kill words (row_notices is discovery's)
    assert data["player_tags"] == ["Kip"]
    assert data["feed"] == {"kill_words": {"cracked": "kill"}, "newest": "top"}
    backup = path.with_name(f"zonewar.json.before-label{feed_labels.LABEL_VERSION}")
    assert json.loads(backup.read_text(encoding="utf-8")) == json.loads(old)
    assert stats["zonewar"]["relabelled"] is True
    (warned,) = [r for r in caplog.records if r.getMessage().startswith("Replaced the HUD preset")]
    assert warned.levelname == "WARNING" and str(backup) in warned.getMessage()
    (code,) = [w for w in res.warnings if w["code"] == "preset_relabelled"]  # --json too
    assert code["message"] == warned.getMessage() and code["files"] == [str(path), str(backup)]
    _, ran = _run(home, monkeypatch, _Mapper())  # once
    assert ran == []


KILL_FEED_MAP = {
    "elements": [{"kind": "kill_feed", "box": [660, 760, 600, 160], "confirmed": True}]
}


def test_a_preset_whose_map_confirmed_a_kill_feed_is_discovered_again_once_for_its_parts(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), label_v=feed_labels.LABEL_VERSION, hud_map=KILL_FEED_MAP)
    old = path.read_text(encoding="utf-8")
    with jsonout.run("analyze") as res:
        stats, ran = _run(home, monkeypatch, _Mapper())
    assert len(ran) == 1 and stats["zonewar"]["relabelled"] is True
    backup = path.with_name(f"zonewar.json.before-feedparts{hud_map.FEED_PARTS_VERSION}")
    assert json.loads(backup.read_text(encoding="utf-8")) == json.loads(old)
    assert not path.with_name(f"zonewar.json.before-label{feed_labels.LABEL_VERSION}").exists()
    (code,) = [w for w in res.warnings if w["code"] == "preset_relabelled"]
    assert code["files"] == [str(path), str(backup)]
    _, ran = _run(home, monkeypatch, _Mapper())  # once
    assert ran == []


@pytest.mark.parametrize(
    "disc",
    [
        {"hud_map": {"elements": [{"kind": "score", "box": [0, 0, 9, 9], "confirmed": True}]}},
        {"hud_map": KILL_FEED_MAP, "feed_parts": hud_map.FEED_PARTS_VERSION},
    ],
    ids=["no-kill-feed", "current"],
)
def test_a_preset_without_a_kill_feed_or_with_current_parts_is_not_discovered_again(
    home: Path, monkeypatch: pytest.MonkeyPatch, disc: dict[str, Any]
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), label_v=feed_labels.LABEL_VERSION, **disc)
    old = path.read_text(encoding="utf-8")
    _, ran = _run(home, monkeypatch, _Mapper())
    assert ran == [] and path.read_text(encoding="utf-8") == old


@pytest.mark.parametrize(
    "mapper",
    [_Mapper(usable=False), _Mapper(ready="m runs on the CPU only, too slow to label")],
    ids=["no-model", "cpu-only"],
)
def test_without_a_model_answering_the_labels_stay(
    home: Path, monkeypatch: pytest.MonkeyPatch, mapper: Any
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir())  # no label_v: an older version
    old = path.read_text(encoding="utf-8")
    _, ran = _run(home, monkeypatch, mapper)
    assert ran == [] and path.read_text(encoding="utf-8") == old


def test_a_discovery_without_labels_keeps_the_preset_and_is_not_tried_again(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), label_v=2, hud_map={})  # topped up before
    old = path.read_text(encoding="utf-8")
    _, ran = _run(home, monkeypatch, _Mapper(), labelled=False)
    assert len(ran) == 1 and path.read_text(encoding="utf-8") == old
    _, ran = _run(home, monkeypatch, _Mapper(), labelled=False)
    assert ran == []  # recorded (hud_map.TRIED_FILE): no discovery again


def test_a_relabel_write_failure_is_recorded_until_the_model_changes(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed write keeps the old preset and skips repeat relabelling (#1595)."""
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), label_v=2, hud_map={})
    old = path.read_bytes()
    save_json = cache.save_json

    def fail_preset_write(target: Path, data: Any, **kwargs: Any) -> None:
        if target == path:
            raise PermissionError("read-only preset")
        save_json(target, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cache, "save_json", fail_preset_write)
        stats, ran = _run(home, monkeypatch, _Mapper())
        assert len(ran) == 1 and not stats["zonewar"]["installed"]
        assert path.read_bytes() == old
        _, ran = _run(home / "another-project", monkeypatch, _Mapper())
        assert ran == []
        assert path.read_bytes() == old

    mapper = _Mapper()
    mapper.model = "ollama@localhost:11434:another-model"
    stats, ran = _run(home, monkeypatch, mapper)
    assert len(ran) == 1 and stats["zonewar"]["relabelled"]


def test_a_current_or_project_preset_is_not_labelled_again(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    _installed(paths.presets_dir(), label_v=feed_labels.LABEL_VERSION, hud_map={})
    _, ran = _run(home, monkeypatch, _Mapper())
    assert ran == []
    (paths.presets_dir() / "zonewar.json").unlink()
    _installed(home / "proj" / "hud_presets", hud_map={})
    _, ran = _run(home, monkeypatch, _Mapper())
    assert ran == []


# --------------------------------------------------------------------------- vision timeouts (#1086)


@pytest.mark.parametrize("answered", [False, True], ids=["no-answer", "partial-answers"])
def test_a_discovery_a_vision_timeout_cut_short_warns_and_is_discovered_again(
    home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, answered: bool
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    steps = ["HUD map", "feed labels"]
    with jsonout.run("analyze") as res:
        stats, ran = _run(home, monkeypatch, _Mapper(), labelled=answered, incomplete=steps)
    assert len(ran) == 1 and stats["zonewar"]["vision_incomplete"] == steps
    (code,) = [w for w in res.warnings if w["code"] == "discovery_timed_out"]
    assert "'zonewar'" in code["message"] and "HUD map, feed labels" in code["message"]
    assert any(
        r.levelname == "WARNING" and r.getMessage() == code["message"] for r in caplog.records
    )
    path = paths.presets_dir() / "zonewar.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["discovery"]["vision_incomplete"] == steps  # installed, marked incomplete
    assert feed_labels.wants_relabel(
        SimpleNamespace(path=path, source="discovered"), paths.presets_dir()
    )
    assert not (paths.cache_dir() / hud_map.TRIED_FILE).is_file()
    from cutpoint.ui import Job, _note_warnings  # noqa: PLC0415

    job = Job("p", "analyze")  # the UI's refine job shows it
    job.result = {"warnings": [code]}
    _note_warnings(job)
    assert any(code["message"] in line for line in job.logs)
    # the next run with a model that answers discovers it again: no "older version" warning
    caplog.clear()
    caplog.set_level("INFO")
    with jsonout.run("analyze") as res:
        stats, ran = _run(home, monkeypatch, _Mapper())
    assert len(ran) == 1 and stats["zonewar"]["relabelled"] is True
    assert [w["code"] for w in res.warnings] == []
    assert any("discovery before timed out" in r.getMessage() for r in caplog.records)
    assert not any("older version" in r.getMessage() for r in caplog.records)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "vision_incomplete" not in data["discovery"]
    assert data["discovery"]["label_v"] == feed_labels.LABEL_VERSION
    _, ran = _run(home, monkeypatch, _Mapper())  # complete now: once
    assert ran == []


def test_a_relabel_that_times_out_keeps_the_preset_and_is_tried_again(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), label_v=2, hud_map={})
    old = path.read_text(encoding="utf-8")
    with jsonout.run("analyze") as res:
        _, ran = _run(home, monkeypatch, _Mapper(), incomplete=["feed labels"])
    assert len(ran) == 1 and path.read_text(encoding="utf-8") == old  # partial: not installed
    assert [w["code"] for w in res.warnings] == ["discovery_timed_out"]
    tried_as = f"{_Mapper.model}|label{feed_labels.LABEL_VERSION}"
    assert not hud_map.tried("zonewar", tried_as, path)  # no mark_tried
    stats, ran = _run(home, monkeypatch, _Mapper())
    assert len(ran) == 1 and stats["zonewar"]["relabelled"] is True


def test_discoveries_a_timeout_cuts_short_stop_after_a_few_tries(
    home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), vision_incomplete=["feed labels"])
    for n in range(1, hud_map.TIMEOUT_TRIES + 1):
        with jsonout.run("analyze") as res:
            _, ran = _run(home, monkeypatch, _Mapper(), incomplete=["feed labels"])
        assert len(ran) == 1
        (code,) = [w for w in res.warnings if w["code"] == "discovery_timed_out"]
        # the try that reaches the cap says how to retry (#1759)
        if n < hud_map.TIMEOUT_TRIES:
            assert code["message"].endswith(f"({n} of {hud_map.TIMEOUT_TRIES} tries used)")
        else:
            assert code["message"].endswith(f"delete {path} to discover it again")
    caplog.set_level("INFO")
    _, ran = _run(home, monkeypatch, _Mapper(), incomplete=["feed labels"])
    assert ran == []  # capped while the preset file stays the same
    (line,) = [
        r
        for r in caplog.records
        if r.levelname == "INFO" and "not discovered again" in r.getMessage()
    ]
    assert "(3 tries timed out); delete it" in line.getMessage()
    other = _Mapper()
    other.model = "ollama@localhost:11434:other"
    _, ran = _run(home, monkeypatch, other)
    assert len(ran) == 1  # another model is tried


def test_a_retry_whose_model_does_not_load_warns_again(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    _installed(paths.presets_dir(), vision_incomplete=["HUD map"])
    slow = _Mapper(ready="the vision model did not load within 300s", load_timed_out=True)
    with jsonout.run("analyze") as res:
        _, ran = _run(home, monkeypatch, slow)
    assert ran == []
    (code,) = [w for w in res.warnings if w["code"] == "discovery_timed_out"]
    assert "(HUD map)" in code["message"]


def test_an_incomplete_project_preset_is_discovered_again(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _installed(home / "proj" / "hud_presets", vision_incomplete=["feed labels"])
    stats, ran = _run(home, monkeypatch, _Mapper())
    assert len(ran) == 1 and stats["zonewar"]["relabelled"] is True
    assert "vision_incomplete" not in json.loads(path.read_text(encoding="utf-8"))["discovery"]


def test_a_model_that_did_not_load_in_time_is_asked_again_next_run(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), label_v=2, hud_map={})
    old = path.read_text(encoding="utf-8")
    slow = _Mapper(ready="the vision model did not load within 300s", load_timed_out=True)
    _, ran = _run(home, monkeypatch, slow)
    assert ran == [] and path.read_text(encoding="utf-8") == old
    assert not (paths.cache_dir() / hud_map.TRIED_FILE).is_file()
    stats, ran = _run(home, monkeypatch, _Mapper())
    assert len(ran) == 1 and stats["zonewar"]["relabelled"] is True


def test_popup_kills_make_a_streak_without_names() -> None:
    from cutpoint.events.tracker import derive_streaks  # noqa: PLC0415

    events = [
        _kill(t, "popup", player_kill=True, player_death=False, verb="kill", victim="")
        for t in (10.0, 15.0)
    ]
    derive_streaks(events)
    assert [e["text"] for e in events if e["type"] == "multikill"] == ["DOUBLE KILL"]


def test_a_popup_kill_read_only_on_a_still_menu_is_no_kill(tmp_path: Path, monkeypatch) -> None:
    """A centre popup sits where results screens draw: a kill line read only while the
    screen holds still with menu text is dropped, and the frames stay a menu."""

    def screen(t: float) -> list[tuple[str, float, float]]:
        if not 20 <= t < 30:
            return [("Hold", 900, 820)]
        out = [("Hull breached", 320, 220), ("Targets destroyed 12", 860, 400)]
        return out + [
            (f"Tab {chr(65 + i)}", 320 + 180 * (i % 4), 760 + 100 * (i // 4)) for i in range(7)
        ]

    preset = menus._preset()  # its notice region read as the player's popup
    preset["regions"][0]["kind"] = "player_popup"
    events, stats = menus._run(
        tmp_path, monkeypatch, menus._Engine(screen), preset, still=lambda t: 20 <= t < 30
    )
    assert stats["static_frames"] == stats["menu_frames"] == 30
    assert not [e for e in events if e["type"] == "kill"]


def _busy(t: float) -> list[tuple[str, float, float]]:
    """Moving gameplay whose HUD shows 24 labels over half the centre cells at 10-40 s, so
    just enough for the menu test's ``cover`` rule (24 boxes, 0.5 of the centre)."""
    out = [("Hold", 900, 820)]
    if 10 <= t < 40:
        out += [
            (f"Mark {chr(65 + 4 * k + 2 * row + i)}", 320 + 240 * k + 60 * i, 230 + 180 * row)
            for k in range(6)
            for row in range(2)
            for i in range(2)
        ]
    return out


def test_popup_lines_partway_through_a_false_menu_stay(tmp_path: Path, monkeypatch) -> None:
    """B1 (#1534 bench): gameplay the menu test takes for a menu keeps the popup's kill and
    assist that turn up partway through it; a results screen opens with its lines."""

    def screen(t: float) -> list[tuple[str, float, float]]:
        out = _busy(t)
        if 20 <= t < 24:
            out.append(("Foe eliminated +10", 860, 600))
        if 30 <= t < 33:
            out.append(("Assist +4", 860, 600))
        return out

    preset = menus._preset()
    preset["regions"][0]["kind"] = "player_popup"
    events, stats = menus._run(tmp_path, monkeypatch, menus._Engine(screen), preset)
    assert stats["menu_frames"] >= 90  # the whole busy stretch is a menu to the test
    assert [(e["type"], e["entry"]) for e in events if e["type"] in ("kill", "assist")] == [
        ("kill", "popup"),
        ("assist", "popup"),
    ]


def test_popup_lines_that_open_with_a_menu_are_dropped(tmp_path: Path, monkeypatch) -> None:
    """A menu or results screen whose kill and assist lines show from its first frame
    reads no kill and no assist, also when the screen does not hold still."""

    def screen(t: float) -> list[tuple[str, float, float]]:
        if not 20 <= t < 30:
            return [("Hold", 900, 820)]
        return [*menus._menu(), ("Foe eliminated +10", 860, 335), ("Assist +4", 860, 485)]

    preset = menus._preset()
    preset["regions"][0]["kind"] = "player_popup"
    events, stats = menus._run(tmp_path, monkeypatch, menus._Engine(screen), preset)
    assert stats["menu_frames"] >= 30
    assert not [e for e in events if e["type"] in ("kill", "assist")]


def test_a_banner_region_still_reads_big_text() -> None:
    """B2: only a popup's other lines turn notices; a banner region's unknown text stays
    ``bigtext`` (announcements and the vision windows read it)."""
    banner = Region("popup", 660, 760, 600, 160, "banner", gate="read", every=1)
    frames = {t: {"popup": ["Sector held"]} for t in (5.0, 6.0)}
    assert [e["type"] for e in _interpret(frames, (banner,))] == ["bigtext"]
    assert [e["type"] for e in _interpret(frames)] == ["notice"]


def test_events_txt_tags_a_popup_kill() -> None:
    """events.txt tells a popup kill from a feed kill (#1534)."""
    from cutpoint.events.report import _event_line  # noqa: PLC0415

    frames = {t: {"popup": ["Foe eliminated +10"]} for t in (10.0, 11.0)}
    (k,) = [e for e in _interpret(frames) if e["type"] == "kill"]
    line = _event_line("rec.mp4", normalize("rec.mp4", k))
    assert line.endswith("OCR kill: Foe eliminated +10 (player popup, player kill)")


def _results(t: float) -> list[tuple[str, float, float]]:
    """A results screen: the options grid with a kill and an assist line from its first frame."""
    return [*menus._menu(), ("Foe eliminated +10", 860, 335), ("Assist +4", 860, 485)]


def _popup_run(tmp_path: Path, monkeypatch, screen, **kw: Any) -> tuple[list[tuple], dict]:
    preset = menus._preset()
    preset["regions"][0]["kind"] = "player_popup"
    events, stats = menus._run(tmp_path, monkeypatch, menus._Engine(screen), preset, **kw)
    return [(e["type"], e["t"]) for e in events if e["type"] in ("kill", "assist")], stats


def test_a_results_screen_right_after_a_false_menu_reads_no_kill(
    tmp_path: Path, monkeypatch
) -> None:
    """F1 (cycle 4): busy gameplay taken for a menu from 10 s, then a still results screen at
    30 s: one menu span, but the screen opens at 30 s, so its lines count for nothing."""

    def screen(t: float) -> list[tuple[str, float, float]]:
        return _results(t) if 30 <= t < 45 else _busy(t)

    got, stats = _popup_run(tmp_path, monkeypatch, screen, still=lambda t: 30 <= t < 45)
    assert stats["menu_spans"] == [[10.0, 45.0]]
    assert got == []


def test_a_results_screen_after_a_filled_gap_reads_no_kill(tmp_path: Path, monkeypatch) -> None:
    """F1 (cycle 4): a false menu at 10-25 s, plain gameplay the ``fill`` rule bridges, then a
    results screen at 32 s: its menu rule starts there, so its lines count for nothing."""

    def screen(t: float) -> list[tuple[str, float, float]]:
        if 32 <= t < 45:
            return _results(t)
        return [("Hold", 900, 820)] if 25 <= t < 32 else _busy(t)

    got, stats = _popup_run(tmp_path, monkeypatch, screen)
    assert stats["menu_spans"] == [[10.0, 45.0]]
    assert got == []


@pytest.mark.parametrize(
    ("changes", "popup", "line"),
    [
        (
            [(5.0, "jump"), (5.34, "text"), (13.34, "fill"), (20.0, "text"), (30.0, "none")],
            11.0,
            ("assist", "Assist +4"),
        ),
        (
            [(8.0, "text"), (16.34, "fill"), (27.0, "text"), (38.0, "none")],
            26.0,
            ("kill", "Foe eliminated +10"),
        ),
        (
            [(15.0, "text"), (25.0, "jump"), (26.0, "text"), (35.0, "none")],
            21.0,
            ("assist", "Assist +4"),
        ),
    ],
    ids=["jump-text-fill", "text-change-after-the-popup", "text-jump-text"],
)
def test_popup_lines_inside_changing_menu_rules_stay(
    tmp_path: Path,
    monkeypatch,
    changes: list[tuple[float, str]],
    popup: float,
    line: tuple[str, str],
) -> None:
    """F1 (cycle 4): the menu rules a gameplay source showed around three popup lines
    (7 s each), shifted to a 60 s source. Each turns up more than 2 s after every screen
    opening before it (a rule change after its first read is none) and stays."""
    from cutpoint.events import ocr_read  # noqa: PLC0415

    def rules(frames: list[dict[str, Any]], **_k: Any) -> tuple[dict[Any, str], dict]:
        out = {}
        for f in frames:
            now = [r for t, r in changes if t <= f["t"] + 1e-6]
            out[f["id"]] = now[-1] if now else "none"
        return out, {}

    monkeypatch.setattr(ocr_read, "menu_rules", rules)

    def screen(t: float) -> list[tuple[str, float, float]]:
        out = [("Hold", 900, 820)]
        if popup <= t < popup + 7:
            out.append((line[1], 860, 600))
        return out

    got, _ = _popup_run(tmp_path, monkeypatch, screen)
    assert got == [(line[0], popup)]


def test_a_popup_that_turns_a_jump_frame_into_cover_stays(tmp_path: Path, monkeypatch) -> None:
    """F1 (cycle 5): gameplay the ``jump`` rule takes for a menu from 10 s, just under half the
    centre covered; a popup at 18 s adds a centre cell, so its frames turn ``cover``. A change
    between the box rules opens no screen, so the kill stays."""
    from cutpoint.events import ocr_read  # noqa: PLC0415

    base = [("Hold", 900, 820)] + [(f"Gauge {chr(65 + j)}", 1450, 730 + 12 * j) for j in range(12)]
    cells = [(c, r) for r in (1, 2) for c in range(1, 7) if (c, r) not in {(1, 1), (2, 1), (3, 1)}]

    def screen(t: float) -> list[tuple[str, float, float]]:
        out = list(base)
        if 10 <= t < 25:
            n = 0  # 2 labels in the first cells, then 1: 14 labels over 9 cells
            for c, r in cells:
                for i in range(2 if n < 9 else 1):
                    out.append((f"Tag {c}{r}{i}", 240 * c + 70 + 50 * i, 180 * r + 40))
                    n += 1
        if 18 <= t < 22:
            out.append(("Foe eliminated +10", 860, 600))
        return out

    seen: list[str] = []
    real = ocr_read.menu_rules

    def spy(frames: list[dict[str, Any]], **kw: Any) -> tuple[dict[Any, str], dict]:
        rules, info = real(frames, **kw)
        for f in frames:
            if not seen or seen[-1] != rules[f["id"]]:
                seen.append(rules[f["id"]])
        return rules, info

    monkeypatch.setattr(ocr_read, "menu_rules", spy)
    got, _ = _popup_run(tmp_path, monkeypatch, screen)
    assert seen == ["none", "jump", "cover", "jump", "none"]  # the popup's text made cover
    assert got == [("kill", 18.0)]
