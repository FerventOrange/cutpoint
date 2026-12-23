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

from cutpoint import cache, paths, selfcheck
from cutpoint.errors import LowMemoryError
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


def _recorded_key(path: str) -> str:
    """The key of the footage's record (which must exist)."""
    record = regions.footage_key(path)
    assert record is not None
    return record.key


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
        project=project,
        srcs=srcs,
        discovered=[],
        reads=[],
        answers=True,
        quiet_own=False,
        fails="",
        seen=[],  # the footage's record as each discovery starts
        records_before={},  # per file name: the record when its read ended
        forget="",  # a file name whose record is deleted when it is read (no prior record)
    )
    monkeypatch.setattr(hud_map, "make_mapper", lambda *a, **k: _Mapper(state))
    monkeypatch.setattr(game_fit, "sample_frames", lambda *a, **k: [])  # the fit check: no text

    def discover_regions(sources, out_dir, game, params, **_):
        state.discovered.append((game, [s.name for s in sources]))
        state.seen.append([regions.footage_key(str(s.path)) for s in sources])
        if state.fails == "raises":
            raise RuntimeError("discovery broke")
        if state.fails == "memory":
            raise LowMemoryError("too little memory")
        if state.fails == "interrupt":
            raise KeyboardInterrupt
        return {"game": game, "source": "discovered", "regions": [asdict(OWN_FEED)]}

    def detect(src, ocr, engine, **_):
        key = regions.game_key_for_path(str(src.path), ocr.game, state.project)
        state.reads.append((src.name, key))
        if state.forget == src.name:
            Path(cache.source_dir(Path(src.path))).joinpath(regions.FOOTAGE_KEY_FILE).unlink(
                missing_ok=True
            )
        state.keys_before = regions.load_game_keys(state.project)  # before a move after this read
        state.records_before[src.name] = regions.footage_key(str(src.path))
        return _read(key, quiet=src.name == "beta.mp4" and (key == GAME or state.quiet_own))

    def stop(run, *a):
        raise _Stop(run)

    monkeypatch.setattr(discover, "discover_regions", discover_regions)
    monkeypatch.setattr(pipeline, "detect_ocr_events", detect)
    monkeypatch.setattr(pipeline, "_vlm_params", stop)

    def run(**kw: Any) -> Any:
        with pytest.raises(_Stop) as info:
            pipeline.run_events(state.project, layers=("ocr",), ocr=OcrParams(), **kw)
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
    assert _recorded_key(beta) == "beta"
    assert _recorded_key(str(ocr_run.srcs[0].path)) == GAME

    ocr_run.discovered.clear()
    ocr_run.reads.clear()
    run = ocr_run.run()
    assert ocr_run.discovered == [] and ocr_run.reads == [("alpha.mp4", GAME), ("beta.mp4", "beta")]
    assert run.feed_moved == [{"source": beta, "from": GAME, "to": "beta"}]


def test_without_vision_the_feed_is_not_discovered_again_and_feed_quiet_warns(ocr_run):
    run = ocr_run.run(vision_detect=False)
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
    # the record is as it was before the move
    after = regions.footage_key(str(ocr_run.srcs[1].path))
    assert after is not None and after == ocr_run.records_before["beta.mp4"]
    assert after.key == GAME and after.moved_from is None  # no record of a move
    assert run.feed_moved == []
    ocr_run.fails = ""
    assert [m["from"] for m in ocr_run.run().feed_moved] == [GAME]  # tried again


def test_a_failed_rediscovery_without_a_record_leaves_the_game_as_fit(ocr_run):
    """No record before the move: the undo writes the preset the source was read with."""
    ocr_run.fails = "raises"
    ocr_run.forget = "beta.mp4"
    beta = str(ocr_run.srcs[1].path)
    ocr_run.run()
    assert ocr_run.discovered == [("beta", ["beta.mp4"])]
    assert ocr_run.seen == [[regions.FootageKey("beta", "feed", GAME)]]
    assert regions.footage_key(beta) == regions.FootageKey(GAME, "fit")


@pytest.mark.parametrize(
    ("fails", "error"),
    [("memory", LowMemoryError), ("interrupt", KeyboardInterrupt)],
)
def test_the_move_is_recorded_before_its_discovery_and_kept_when_it_is_stopped(
    ocr_run, fails, error
):
    """Ctrl+C or too little memory keep the key and the attempt, in the footage's record too
    (a new project must not move the source again)."""
    ocr_run.fails = fails
    beta = str(ocr_run.srcs[1].path)
    with pytest.raises(error):
        pipeline.run_events(ocr_run.project, layers=("ocr",), ocr=OcrParams())
    moved = regions.FootageKey("beta", "feed", GAME)
    assert ocr_run.seen == [[moved]]  # already written when the discovery started
    assert regions.footage_key(beta) == moved
    entry = regions.load_game_keys(ocr_run.project)[regions.source_id(beta)]
    assert entry["key"] == "beta" and entry["feed_from"] == GAME


def test_a_new_project_reads_a_moved_source_with_its_key_and_moves_it_no_more(ocr_run, tmp_path):
    """The move is in the footage's record (#1587): project B over the same footage reads the
    source with the preset it was moved to, marked as moved, and a feed that still misses
    there neither discovers nor makes another key."""
    ocr_run.quiet_own = True
    beta = str(ocr_run.srcs[1].path)
    ocr_run.run()
    assert ocr_run.discovered == [("beta", ["beta.mp4"])]
    assert regions.footage_key(beta) == regions.FootageKey("beta", "feed", GAME)

    ocr_run.discovered.clear()
    ocr_run.reads.clear()
    ocr_run.project = tmp_path / "other-project"
    run = ocr_run.run()
    entry = regions.load_game_keys(ocr_run.project)[regions.source_id(beta)]
    assert entry["key"] == "beta" and entry["feed_from"] == GAME
    assert ("beta.mp4", "beta") in ocr_run.reads
    assert ocr_run.discovered == []
    assert regions.load_preset("beta-2") is None
    assert regions.footage_key(beta) == regions.FootageKey("beta", "feed", GAME)
    assert [m["to"] for m in run.feed_moved] == ["beta"]


def test_a_record_that_cannot_be_written_is_warned_once_for_the_move_and_its_undo(
    ocr_run, monkeypatch, caplog
):
    """The move and its undo are two different records of one source, written by one run of
    the discovery: a failing write is one WARNING for it there (#1587)."""
    save = cache.save_json

    def locked(path, data, **kw):
        if Path(path).name == regions.FOOTAGE_KEY_FILE:
            raise PermissionError(13, "Permission denied", str(path))
        save(path, data, **kw)

    monkeypatch.setattr(cache, "save_json", locked)
    ocr_run.fails = "raises"
    with caplog.at_level("INFO"):
        ocr_run.run()
    assert ocr_run.discovered == [("beta", ["beta.mp4"])]
    texts = [(r.levelname, r.message) for r in caplog.records]
    start = next(i for i, (_, m) in enumerate(texts) if "discovering the HUD of this source" in m)
    again = [m for lvl, m in texts[start:] if lvl == "WARNING" and "could not record" in m]
    assert [m.split(":")[0] for m in again] == ["beta.mp4"]
    assert "Permission denied" in again[0]


def test_a_forced_discovery_keeps_the_moved_from_mark_for_new_projects(ocr_run, tmp_path):
    """#1587: running the project again with discovery forced rewrites its decisions; the
    footage's record still says the source was moved from the game's preset, so a new project
    does not move it again."""
    ocr_run.quiet_own = True
    beta = str(ocr_run.srcs[1].path)
    ocr_run.run()
    assert regions.footage_key(beta) == regions.FootageKey("beta", "feed", GAME)

    ocr_run.run(discover=True)
    record = regions.footage_key(beta)
    assert record is not None and record.moved_from == GAME

    ocr_run.discovered.clear()
    ocr_run.project = tmp_path / "other-project"
    ocr_run.run()
    assert ocr_run.discovered == []


def test_an_old_project_run_again_records_the_move_for_new_projects(ocr_run, tmp_path):
    """#1587 (Q202 b): a project that moved a source before records existed (``feed_from`` in
    its ``game_keys.json``, no ``game_key.json``) writes the record when it runs again, with
    the key the move left, so a new project reads the source with its preset and moves it no
    more."""
    ocr_run.quiet_own = True
    alpha, beta = (str(s.path) for s in ocr_run.srcs)
    ocr_run.run()
    for path in (alpha, beta):
        Path(cache.source_dir(Path(path))).joinpath(regions.FOOTAGE_KEY_FILE).unlink()
    ocr_run.discovered.clear()
    ocr_run.reads.clear()

    ocr_run.run()  # the old project again: decided, nothing to discover or move
    assert ocr_run.discovered == []
    assert regions.footage_key(beta) == regions.FootageKey("beta", "fit", GAME)
    assert regions.footage_key(alpha) == regions.FootageKey(GAME, "fit", None)

    ocr_run.project = tmp_path / "other-project"
    ocr_run.reads.clear()
    run = ocr_run.run()
    assert ocr_run.discovered == []
    assert ("beta.mp4", "beta") in ocr_run.reads
    entry = regions.load_game_keys(ocr_run.project)[regions.source_id(beta)]
    assert entry["key"] == "beta" and entry["feed_from"] == GAME
    assert [m["to"] for m in run.feed_moved] == ["beta"]
