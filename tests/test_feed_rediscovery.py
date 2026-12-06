"""#1491: a source whose kill feed reads almost nothing with its game's HUD preset while
kill-game events read elsewhere on screen gets its HUD discovered again, alone, under a key of
its own (only with a vision model). Invented game ``neon-drift``, synthetic presets, faked
discovery and OCR."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cutpoint import paths, selfcheck
from cutpoint.events import discover, feed_labels, game_fit, hud_map, pipeline, regions
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.regions import Region
from cutpoint.events.report import normalize
from events_fakes import stub_run_events
from hud_fixtures import write_preset

GAME = "neon-drift"  # the first guess of the folder "Neon Drift"
OWN_FEED = Region(name="feed", x=40, y=120, w=500, h=300, kind="feed")


class _Stop(Exception):
    """Raised where the VLM layer would start: the OCR layer is done."""

    def __init__(self, run: Any) -> None:
        self.run = run


class _Mapper:
    """A vision HUD mapper whose model answers while ``state.answers``."""

    def __init__(self, state: Any) -> None:
        self.state = state

    def usable(self, *, top_up: bool = False) -> bool:
        return self.state.answers

    def release(self) -> None:
        pass


def _preset(game: str) -> dict[str, Any]:
    return {
        "game": game,
        "source": "discovered",
        "regions": [
            {"name": "feed", "x": 1400, "y": 40, "w": 500, "h": 160, "kind": "feed"},
            {"name": "big", "x": 600, "y": 400, "w": 700, "h": 200, "kind": "bigtext"},
        ],
    }


def _read(key: str, quiet: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One source's OCR read: a feed of 10 (quiet) or 400 lines in 1 h of gameplay, and six
    payoff banners read in the big-text region (outside the feed)."""
    kills = [
        {"t": 60.0 * i, "type": "banner", "text": "ROUND WON", "region": "big", "kind": "ocr"}
        for i in range(6)
    ]
    feed = {"label": "feed", "lines": 10 if quiet else 400, "hours": 1.0}
    return kills, {"game": key, "frames": 100, "menu_frames": 0, "feed_regions": {"feed": feed}}


@pytest.fixture
def ocr_run(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """``run_events`` of two sources of the game folder ``Neon Drift`` with the OCR layer only,
    stopped after it (``run(**kw)`` returns the run's state). The game's preset was installed
    before; its feed misses the feed of ``beta.mp4`` (quiet) until it has a preset of its own
    (also then with ``quiet_own``). The vision model answers while ``answers``."""
    project = tmp_path / "proj"
    srcs = []
    for name in ("alpha.mp4", "beta.mp4"):
        path = tmp_path / "Neon Drift" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
        srcs.append(SimpleNamespace(path=path, name=name, duration=600.0, io_path=path))
    write_preset(paths.presets_dir(), _preset(GAME))
    stub_run_events(monkeypatch, srcs, {"style": "gaming", "style_base": "gaming"})
    monkeypatch.setattr(pipeline, "OcrEngine", lambda: None)
    monkeypatch.setattr(
        pipeline,
        "_vision_client",
        lambda *a: (SimpleNamespace(provider_name="ollama"), False, None),
    )
    monkeypatch.setattr(feed_labels, "make_labeler", lambda *a, **k: lambda *a, **k: {})
    state = SimpleNamespace(
        project=project, srcs=srcs, discovered=[], reads=[], answers=True, quiet_own=False, fails=""
    )
    monkeypatch.setattr(hud_map, "make_mapper", lambda *a, **k: _Mapper(state))
    monkeypatch.setattr(game_fit, "sample_frames", lambda *a, **k: [])  # the fit check: no text

    def discover_regions(sources, out_dir, game, params, **_):
        state.discovered.append((game, [s.name for s in sources]))
        if state.fails == "raises":
            raise RuntimeError("discovery broke")
        return {"game": game, "source": "discovered", "regions": [asdict(OWN_FEED)]}

    def detect(src, ocr, engine, **_):
        key = regions.game_key_for_path(str(src.path), ocr.game, project)
        state.reads.append((src.name, key))
        state.keys_before = regions.load_game_keys(project)  # before a move after this read
        return _read(key, quiet=src.name == "beta.mp4" and (key == GAME or state.quiet_own))

    def stop(run, *a):
        raise _Stop(run)

    monkeypatch.setattr(discover, "discover_regions", discover_regions)
    monkeypatch.setattr(pipeline, "detect_ocr_events", detect)
    monkeypatch.setattr(pipeline, "_vlm_params", stop)

    def run(**kw: Any) -> Any:
        with pytest.raises(_Stop) as info:
            pipeline.run_events(project, layers=("ocr",), ocr=OcrParams(), **kw)
        return info.value.run

    state.run = run
    return state


def test_a_feed_that_misses_on_one_source_is_discovered_again_for_that_source(ocr_run, caplog):
    with caplog.at_level("INFO"):
        run = ocr_run.run()
    assert ocr_run.discovered == [("beta", ["beta.mp4"])]  # that source alone
    assert ocr_run.reads == [("alpha.mp4", GAME), ("beta.mp4", GAME), ("beta.mp4", "beta")]
    assert any(m.startswith("beta.mp4: the kill feed region") for m in caplog.messages)
    beta = str(ocr_run.srcs[1].path)
    assert run.feed_moved == [{"source": beta, "from": GAME, "to": "beta"}]
    # the game's preset stays; the source's own is installed and later runs read with it
    assert [r.name for r in regions.load_preset(GAME).regions] == ["feed", "big"]
    assert regions.load_preset("beta") is not None
    entry = regions.load_game_keys(ocr_run.project)[regions.source_id(beta)]
    assert entry["key"] == "beta" and entry["feed_from"] == GAME
    # the footage's record follows the move (#1587): a new project reads it with that preset
    assert regions.footage_key(beta) == "beta"
    assert regions.footage_key(str(ocr_run.srcs[0].path)) == GAME

    ocr_run.discovered.clear()
    ocr_run.reads.clear()
    run = ocr_run.run()
    assert ocr_run.discovered == [] and ocr_run.reads == [("alpha.mp4", GAME), ("beta.mp4", "beta")]
    assert run.feed_moved == [{"source": beta, "from": GAME, "to": "beta"}]


def test_without_vision_the_feed_is_not_discovered_again_and_feed_quiet_warns(ocr_run):
    run = ocr_run.run(vision=False)
    assert run.rediscover is None
    assert ocr_run.discovered == []
    assert ocr_run.reads == [("alpha.mp4", GAME), ("beta.mp4", GAME)]
    assert run.feed_moved == []
    assert not any(e.get("feed_from") for e in regions.load_game_keys(ocr_run.project).values())
    beta = str(ocr_run.srcs[1].path)
    assert _feed_quiet_files(run, ocr_run.srcs) == [beta]  # the rule held: vision was off


def _feed_quiet_files(run: Any, srcs: list[Any]) -> list[str]:
    """The sources ``feed_quiet`` names over the run's OCR reads."""
    ev = {
        "sources": [str(s.path) for s in srcs],
        "stats": {"ocr": run.stats["ocr"]},
        "events": [normalize(p, e) for p, evs in run.layer1.items() for e in evs],
    }
    found = selfcheck.feed_quiet({"style": "gaming", "style_base": "gaming"}, ev)
    assert [f["code"] for f in found] in ([], ["feed_quiet"])
    return found[0]["files"] if found else []


def test_a_vision_model_that_does_not_answer_moves_no_source(ocr_run):
    ocr_run.answers = False
    run = ocr_run.run()
    assert ocr_run.discovered == []
    assert ocr_run.reads == [("alpha.mp4", GAME), ("beta.mp4", GAME)]
    assert run.feed_moved == []
    assert not any(e.get("feed_from") for e in regions.load_game_keys(ocr_run.project).values())


def test_a_source_is_moved_once_ever_and_feed_quiet_warns_when_its_own_preset_misses_too(ocr_run):
    ocr_run.quiet_own = True
    beta = str(ocr_run.srcs[1].path)
    moved = [{"source": beta, "from": GAME, "to": "beta"}]
    run = ocr_run.run()
    assert run.feed_moved == moved
    run = ocr_run.run()
    assert ocr_run.discovered == [("beta", ["beta.mp4"])]  # one discovery over both runs
    assert run.feed_moved == moved
    assert _feed_quiet_files(run, ocr_run.srcs) == [beta]
    # --discover-regions checks every source again: the mark stays, so it is not moved again
    ocr_run.discovered.clear()
    ocr_run.run(discover=True)
    assert [g for g, names in ocr_run.discovered if names == ["beta.mp4"]] == []
    entry = regions.load_game_keys(ocr_run.project)[regions.source_id(beta)]
    assert entry["feed_from"] == GAME


@pytest.mark.parametrize("fails", ["raises", "no preset"])
def test_a_failed_rediscovery_restores_the_sources_key(ocr_run, monkeypatch, fails):
    """A discovery that fails or makes no preset (its preset does not load) does not count: the
    source's entry in game_keys.json is as it was, so a later run may try again."""
    ocr_run.fails = fails
    load = pipeline.load_preset

    def no_own_preset(game, project=None):
        return None if ocr_run.fails == "no preset" and game == "beta" else load(game, project)

    monkeypatch.setattr(pipeline, "load_preset", no_own_preset)
    run = ocr_run.run()
    assert ocr_run.discovered == [("beta", ["beta.mp4"])]
    assert ocr_run.reads == [("alpha.mp4", GAME), ("beta.mp4", GAME)]  # its read is kept
    assert regions.load_game_keys(ocr_run.project) == ocr_run.keys_before
    assert regions.footage_key(str(ocr_run.srcs[1].path)) == GAME  # no record of a move
    assert run.feed_moved == []
    ocr_run.fails = ""
    assert [m["from"] for m in ocr_run.run().feed_moved] == [GAME]  # tried again
