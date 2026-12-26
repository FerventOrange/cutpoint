"""#1759: a HUD discovery a vision timeout cut short stays visible after the run: events.json
``settings.discovery_cut_short`` and a ``discovery_timed_out`` warning on every later run that
reads with that preset, also without a vision model, until a discovery completes. Invented game
``glass-orbit``, synthetic presets, faked discovery, OCR and vision model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cutpoint import jsonout, paths
from cutpoint.events import discover, feed_labels, game_fit, hud_map, pipeline
from cutpoint.events.killfeed import OcrParams
from events_fakes import stub_run_events
from hud_fixtures import write_preset

GAME = "glass-orbit"  # the first guess of the folder "Glass Orbit"
FEED = {"name": "feed", "x": 1400, "y": 40, "w": 500, "h": 160, "kind": "feed"}
TRIED_AS = f"ollama@localhost:11434:m|label{feed_labels.LABEL_VERSION}"


class _Stop(Exception):
    """Raised where the VLM layer would start: the OCR layer is done."""

    def __init__(self, run: Any) -> None:
        self.run = run


class _Mapper:
    """A vision HUD mapper whose model answers while ``state.answers``; ``state.consent``: the
    Vision consent it needs (a top-up is then not usable, as the real one)."""

    model = "ollama@localhost:11434:m"
    load_timed_out = False

    def __init__(self, state: Any) -> None:
        self.state = state
        self.rater = SimpleNamespace(consent_needed=state.consent)

    def usable(self, *, top_up: bool = False) -> bool:
        return self.state.answers and not (top_up and self.state.consent)

    def ready(self) -> str | None:
        return None

    def release(self) -> None:
        pass


@pytest.fixture
def ocr_run(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """``run_events`` of one source of the game folder ``Glass Orbit``, OCR layer only, stopped
    after it: ``run(vision=..., timeout=...)`` returns the run's state and its ``--json``
    warnings; the discovery's vision calls time out while ``timeout``."""
    path = tmp_path / "Glass Orbit" / "alpha.mp4"
    path.parent.mkdir()
    path.write_bytes(b"x")
    src = SimpleNamespace(path=path, name=path.name, duration=600.0, io_path=path)
    stub_run_events(monkeypatch, [src], {"style": "gaming", "style_base": "gaming"})
    monkeypatch.setattr(pipeline, "OcrEngine", lambda: None)
    monkeypatch.setattr(
        pipeline,
        "_vision_client",
        lambda *a: (SimpleNamespace(provider_name="ollama"), False, None),
    )
    monkeypatch.setattr(feed_labels, "make_labeler", lambda *a, **k: lambda *a, **k: {})
    state = SimpleNamespace(src=str(path), timeout=False, discovered=0, answers=True, consent=None)
    monkeypatch.setattr(hud_map, "make_mapper", lambda *a, **k: _Mapper(state))
    monkeypatch.setattr(game_fit, "sample_frames", lambda *a, **k: [])

    def discover_regions(sources, out_dir, game, params, **_):
        state.discovered += 1
        disc: dict[str, Any] = {"label_v": feed_labels.LABEL_VERSION, "hud_map": {}}
        if state.timeout:
            disc["vision_incomplete"] = ["feed labels"]
        return {"game": game, "source": "discovered", "regions": [FEED], "discovery": disc}

    def detect(src, ocr, engine, **_):
        return [], {"game": GAME, "frames": 100, "menu_frames": 0}

    def stop(run, *a):
        raise _Stop(run)

    monkeypatch.setattr(discover, "discover_regions", discover_regions)
    monkeypatch.setattr(pipeline, "detect_ocr_events", detect)
    monkeypatch.setattr(pipeline, "_vlm_params", stop)

    def run(*, vision: bool = True, timeout: bool = False) -> tuple[Any, list[dict[str, Any]]]:
        state.timeout = timeout
        with jsonout.run("events") as res, pytest.raises(_Stop) as info:
            pipeline.run_events(
                tmp_path / "proj", layers=("ocr",), ocr=OcrParams(), vision_detect=vision
            )
        return info.value.run, [w for w in res.warnings if w["code"] == "discovery_timed_out"]

    state.run = run
    return state


def test_a_cut_short_discovery_is_recorded_and_warned_on_each_run_until_it_completes(ocr_run):
    """#1759: the run whose discovery timed out warns once and records it; a later run without
    a vision model warns again and says how to retry; a discovery that completes clears both."""
    preset = paths.presets_dir() / f"{GAME}.json"
    record = {
        "preset": GAME,
        "sources": [ocr_run.src],
        "steps": ["feed labels"],
        "tries": 0,
        "cap": hud_map.TIMEOUT_TRIES,
    }
    run, warned = ocr_run.run(timeout=True)
    assert ocr_run.discovered == 1 and run.cut_short == [record]
    (now,) = warned  # the discovery's warning, not the reminder too
    first = f"The vision model timed out in the HUD discovery for {GAME!r}"
    assert now["message"].startswith(first)
    assert now["message"].endswith("discovers it again (0 of 3 tries used)")

    run, warned = ocr_run.run(vision=False)
    assert ocr_run.discovered == 1 and run.cut_short == [record]
    (later,) = warned
    assert later["files"] == [ocr_run.src]
    assert later["message"] == (
        f"The HUD preset for {GAME!r} ({preset}) was discovered while the vision model timed out "
        "(feed labels): its kill feed and other HUD regions may be missing or wrong, so this "
        "run may read no kills. This run had no vision model, so it could not discover it "
        "again. Run again with a vision model to discover it again (0 of 3 tries "
        "used)"
    )

    run, warned = ocr_run.run()  # the model answers: discovered again, complete
    assert ocr_run.discovered == 2 and run.cut_short == [] and warned == []
    run, warned = ocr_run.run(vision=False)
    assert run.cut_short == [] and warned == []


def _capped(path: Path) -> None:
    for _ in range(hud_map.TIMEOUT_TRIES):
        hud_map.mark_timed_out(GAME, TRIED_AS, path, "the vision model timed out")


CUT = {"vision_incomplete": ["HUD map"]}
LEADS = {
    "none": "This run had no vision model, so it could not discover it again. ",
    "no answer": "The vision model did not answer in this run, so it could not discover it again. ",
    "consent": "The vision model needs your consent before frames are sent to it, so this run "
    "could not discover it again. ",
}


@pytest.mark.parametrize(
    ("how", "disc", "tried", "says", "stopped"),
    [
        ("none", CUT, None, "Run again with a vision model to discover it again (0 of 3", None),
        (
            "none",
            CUT,
            _capped,
            "again 3 times with one vision model while it timed out",
            "timed out 3 times",
        ),
        (
            "none",
            CUT,
            lambda p: hud_map.mark_tried(GAME, TRIED_AS, p, "the vision model gave no labels"),
            "with one vision model gave nothing (the vision model gave no labels)",
            "the vision model gave no labels",
        ),
        ("none", {"label_v": feed_labels.LABEL_VERSION}, None, None, None),  # completed
        ("none", None, None, None, None),  # an old preset without a discovery record: no crash
        (
            "no answer",
            CUT,
            None,
            "Check that it is running, then run again to discover it again (0 of 3 tries used)",
            None,
        ),
        (
            "consent",
            CUT,
            None,
            'Allow it in the Models tab of `cutpoint ui` (Vision role), or add "ollama-vision" '
            "to vision_assistant.consent in config.json, then run again to discover it again "
            "(0 of 3 tries used)",
            None,
        ),
    ],
    ids=[
        "tries-left",
        "capped",
        "stopped-otherwise",
        "complete",
        "old-preset",
        "model-not-answering",
        "consent-needed",
    ],
)
def test_a_run_without_vision_reads_the_cut_short_state_from_the_preset(
    ocr_run, how: str, disc: Any, tried: Any, says: str | None, stopped: str | None
) -> None:
    """#1759: without a vision model that answers, only the preset file
    (``discovery.vision_incomplete``) and its attempt records tell that its discovery was cut
    short; the reminder says why this run could not retry and how to: after the cap, or once an
    attempt gave nothing, deleting the preset."""
    data: dict[str, Any] = {"game": GAME, "source": "discovered", "regions": [FEED]}
    if disc is not None:
        data["discovery"] = {"params": {}, **disc}
    path = write_preset(paths.presets_dir(), data)
    if tried is not None:
        tried(path)
    ocr_run.answers = how != "no answer"
    ocr_run.consent = "ollama-vision" if how == "consent" else None
    run, warned = ocr_run.run(vision=how != "none")
    if says is None:
        assert run.cut_short == [] and warned == []
        return
    assert ocr_run.discovered == 0  # no retry
    (rec,) = run.cut_short
    assert rec.get("stopped") == stopped
    (w,) = warned
    assert f"so this run may read no kills. {LEADS[how]}" in w["message"]
    assert says in w["message"]
    # another model would still try: said, so deleting the preset is not the only way
    delete = f"delete {path} to discover it again (another vision model tries again)"
    assert w["message"].endswith(delete) == (stopped is not None)


def test_the_tries_are_those_of_the_model_that_runs_next_when_it_is_known(home: Path) -> None:
    """#1759: one model's capped tries do not tell a run with another model to delete the
    preset; without a known model the highest count is "up to"."""
    path = write_preset(paths.presets_dir(), {"game": GAME, "regions": [FEED]})
    _capped(path)
    hud_map.mark_timed_out(GAME, f"other|label{feed_labels.LABEL_VERSION}", path, "timed out")
    other = hud_map.cut_short_state(GAME, path, "other")
    assert other == {"tries": 1, "cap": 3}
    hint = hud_map.cut_short_hint(other, path, model_known=True)
    assert (
        hint
        == "The next run with a vision model that answers discovers it again (1 of 3 tries used)"
    )
    anyone = hud_map.cut_short_state(GAME, path)
    assert anyone == {"tries": 3, "cap": 3, "stopped": "timed out 3 times"}
    hint = hud_map.cut_short_hint(anyone, path, model_known=False, missing="none")
    assert hint == (
        "This run had no vision model, so it could not discover it again. It was discovered "
        "again 3 times with one vision model while it timed out, so it is not discovered again "
        f"with that model until the preset changes; delete {path} to discover it again "
        "(another vision model tries again)"
    )
    tries_left = hud_map.cut_short_hint({"tries": 2, "cap": 3}, path, model_known=False)
    assert tries_left.endswith("(up to 2 of 3 tries used)")


def test_a_skipped_retry_says_its_real_reason(ocr_run, caplog) -> None:
    """#1759: a cut-short preset whose discovery again gave no labels (not a timeout) is not
    said to be skipped "after 3 tries"."""
    path = write_preset(
        paths.presets_dir(),
        {
            "game": GAME,
            "source": "discovered",
            "regions": [FEED],
            "discovery": {"params": {}, "vision_incomplete": ["feed labels"]},
        },
    )
    hud_map.mark_tried(GAME, TRIED_AS, path, "the vision model gave no labels")
    with caplog.at_level("INFO"):
        _, warned = ocr_run.run()
    assert ocr_run.discovered == 0
    (line,) = [m for m in caplog.messages if "is not discovered again with this model" in m]
    assert "(the vision model gave no labels)" in line and "tries" not in line
    (w,) = warned  # no discovery ran: the reminder
    assert w["message"].endswith(
        "Discovering it again with this vision model gave nothing (the vision model gave no "
        "labels), so it is not discovered again with that model until the preset changes; "
        f"delete {path} to discover it again"
    )
