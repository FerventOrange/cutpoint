"""The vision HUD map's switch, on by default (#1485), and same-kind containment (#1083)."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cutpoint import cli, config
from cutpoint.config import Config
from cutpoint.events import cli as events_cli
from cutpoint.events import hud_map
from cutpoint.events.killfeed import OcrParams


def test_hud_map_on_by_default_and_off_with_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert Config.__dataclass_fields__["hud_map"].default is True
    assert OcrParams().hud_map is True
    # not in the cache key: a map shows in the preset's regions
    assert OcrParams(hud_map=False).key("g") == OcrParams().key("g")
    cfg = tmp_path / "config.json"
    monkeypatch.setenv("CUTPOINT_CONFIG", str(cfg))
    for text, want in (("{}", True), ('{"hud_map": false}', False), ('{"hud_map": true}', True)):
        cfg.write_text(text, encoding="utf-8")
        config.get_config.cache_clear()
        assert config.hud_map_default() is want
    cfg.write_text('{"hud_map": "no"}', encoding="utf-8")
    config.get_config.cache_clear()
    with pytest.raises(ValueError, match="hud_map"):
        config.get_config()
    config.get_config.cache_clear()


def test_flag_pair_parses() -> None:
    p = argparse.ArgumentParser()
    cli._add_hud_map_argument(p)
    assert p.parse_args([]).hud_map is None
    assert p.parse_args(["--hud-map"]).hud_map is True
    assert p.parse_args(["--no-hud-map"]).hud_map is False


def test_events_follows_a_recorded_off(tmp_path: Path) -> None:
    hl = tmp_path / "highlights.json"
    hl.write_text(json.dumps({"settings": {"hud_map_off": True}}), encoding="utf-8")
    args = argparse.Namespace(project=tmp_path, hud_map=None)
    assert events_cli._hud_map(args) is False
    assert events_cli._hud_map(argparse.Namespace(project=tmp_path, hud_map=True)) is True
    # an analysis without the key (older ones too) ran with the map
    hl.write_text(json.dumps({"settings": {}}), encoding="utf-8")
    assert events_cli._hud_map(args) is True


class _Calls:
    def __init__(self) -> None:
        self.begun = 0

    def usable(self) -> bool:
        return True

    def begin(self, *_: object) -> None:
        self.begun += 1
        raise AssertionError("no vision call with the map off")


def test_mapper_off_makes_no_call(tmp_path: Path) -> None:
    calls: Any = _Calls()
    mapper = hud_map.HudMapper(SimpleNamespace(consent_needed=None), None, calls, maps=False)
    assert mapper([], [{"t": 0}], tmp_path / "frames") is None
    assert calls.begun == 0


def _r(name: str, kind: str, x: int, y: int, w: int, h: int) -> SimpleNamespace:
    return SimpleNamespace(name=name, kind=kind, x=x, y=y, w=w, h=h)


def _names(regions: list[SimpleNamespace], vision: set[str] | None = None) -> list[str]:
    return [r.name for r in hud_map.drop_contained(regions, vision or set())]


def test_banner_in_banner_drops_the_contained_one() -> None:
    regions = [
        _r("banner", "banner", 0, 0, 400, 100),
        _r("vision_banner", "banner", 50, 10, 200, 50),
    ]
    assert _names(regions, {"vision_banner"}) == ["banner"]
    # b lies 91% inside c and is dropped; a lies wholly inside b, not inside c: a stays
    c = _r("banner", "banner", 0, 0, 1000, 60)
    b = _r("vision_banner", "banner", 900, 0, 110, 60)
    a = _r("banner2", "banner", 1001, 0, 9, 60)
    assert _names([c, b, a], {"vision_banner"}) == ["banner", "banner2"]
    assert _names([a, b, c], {"vision_banner"}) == ["banner2", "banner"]


def test_other_kinds_and_half_overlaps_are_kept() -> None:
    notice_in_banner = [_r("banner", "banner", 0, 0, 400, 100), _r("n", "notice", 10, 10, 50, 20)]
    assert _names(notice_in_banner) == ["banner", "n"]
    score_in_notice = [_r("n", "notice", 0, 0, 400, 100), _r("s", "score", 10, 10, 50, 20)]
    assert _names(score_in_notice) == ["n", "s"]
    half = [_r("a", "banner", 0, 0, 100, 100), _r("b", "banner", 50, 0, 100, 100)]
    assert _names(half) == ["a", "b"]


def test_near_identical_pair_keeps_one_deterministically() -> None:
    pair = [_r("vision_banner", "banner", 0, 0, 100, 100), _r("banner", "banner", 2, 0, 100, 100)]
    assert _names(pair, {"vision_banner"}) == ["banner"]  # the non-vision one
    assert _names(pair) == ["vision_banner"]  # alike: the earlier one
    assert _names(list(reversed(pair))) == ["banner"]
    # each 90% inside the other but of different sizes: the larger stays, in either order
    small, large = _r("a", "banner", 0, 0, 100, 10), _r("b", "banner", 0, 0, 111, 10)
    assert _names([small, large]) == ["b"]
    assert _names([large, small]) == ["b"]
    assert _names([small, large], {"b"}) == ["b"]  # the larger even from the vision map


def test_top_up_check_never_crosses_kinds() -> None:
    regs = [{"name": "banner", "kind": "banner", "x": 0, "y": 0, "w": 400, "h": 100}]
    assert hud_map.contained_same_kind((50, 10, 200, 50), "banner", regs)
    assert not hud_map.contained_same_kind((50, 10, 200, 50), "notice", regs)
    assert not hud_map.contained_same_kind((300, 0, 200, 100), "banner", regs)
