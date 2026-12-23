"""Regression test for #1909: ``cutpoint events`` on a podcast (style ``commentary``) without a
HUD preset ran HUD region discovery, which read the show's logo as announcements."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cutpoint.events import pipeline
from cutpoint.events import regions as hud
from cutpoint.events.killfeed import OcrParams
from ocr_helpers import StopAtVlm, stub_ocr_layer


def test_no_hud_discovery_for_commentary_footage_unless_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HUD discovery ran on commentary footage (a podcast's logo became announcements, #1909)."""
    src = SimpleNamespace(path=tmp_path / "show.mp4", name="show.mp4", duration=600.0)
    stub_ocr_layer(monkeypatch, [src], {"style": "commentary", "style_base": "commentary"})
    discovered: list[object] = []
    monkeypatch.setattr(pipeline, "_discover", lambda *a, **k: discovered.append(a) or {})
    monkeypatch.setattr(pipeline, "detect_ocr_events", lambda *a, **k: ([], {}))

    with pytest.raises(StopAtVlm):  # stops after the OCR layer
        pipeline.run_events(tmp_path / "proj", layers=("ocr",), ocr=OcrParams())

    assert not discovered, "HUD discovery ran on commentary footage"


def _discovery_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sources: list[SimpleNamespace],
    hl: dict,
    **kw: Any,
) -> list[list[object]]:
    """Run the OCR layer over ``sources`` (``kw``: more ``run_events`` arguments) and return
    the sources each discovery got."""
    stub_ocr_layer(monkeypatch, sources, hl)
    got: list[list[object]] = []
    monkeypatch.setattr(pipeline, "_discover", lambda *a, **k: got.append(list(a[1])) or {})
    monkeypatch.setattr(pipeline, "detect_ocr_events", lambda *a, **k: ([], {}))
    with pytest.raises(StopAtVlm):
        pipeline.run_events(tmp_path / "proj", layers=("ocr",), ocr=OcrParams(), **kw)
    return got


def _src(tmp_path: Path, name: str) -> SimpleNamespace:
    return SimpleNamespace(path=tmp_path / name, name=name, duration=600.0)


def _entry(tmp_path: Path, name: str, category: str, ambiguous: bool = False) -> dict:
    return {"path": str(tmp_path / name), "category": category, "ambiguous": ambiguous}


def test_mixed_project_discovers_only_the_gameplay_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A podcast next to a gameplay file: the podcast's logo must not make a preset (#1909)."""
    game, show = _src(tmp_path, "game.mp4"), _src(tmp_path, "show.mp4")
    hl = {
        "style": "gaming",
        "style_base": "gaming",
        "detection": {
            "sources": [
                _entry(tmp_path, "game.mp4", "gameplay"),
                _entry(tmp_path, "show.mp4", "talk"),
            ]
        },
    }
    got = _discovery_sources(monkeypatch, tmp_path, [game, show], hl)
    assert got == [[game]]


def test_explicit_funny_style_discovers_gameplay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--style funny`` records no detection; its analysis reads the HUD, so discovery runs."""
    game = _src(tmp_path, "game.mp4")
    got = _discovery_sources(
        monkeypatch, tmp_path, [game], {"style": "funny", "style_base": "funny"}
    )
    assert got == [[game]]


def test_reranked_to_gaming_discovers_talk_detected_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto took a game for talk; the user re-ranked it to ``gaming``: discovery runs for it."""
    game = _src(tmp_path, "game.mp4")
    hl = {
        "style": "gaming",
        "style_base": "gaming",
        "settings": {"reranked": {"from": "commentary"}},
        "detection": {"sources": [_entry(tmp_path, "game.mp4", "talk")]},
    }
    got = _discovery_sources(monkeypatch, tmp_path, [game], hl)
    assert got == [[game]]


COMMENTARY = {"style": "commentary", "style_base": "commentary"}


def test_discover_regions_discovers_commentary_footage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--discover-regions`` asks for discovery: it runs on a ``commentary`` project too."""
    show = _src(tmp_path, "show.mp4")
    assert _discovery_sources(monkeypatch, tmp_path, [show], COMMENTARY, discover=True) == [[show]]


def test_commentary_footage_with_a_preset_named_like_its_folder_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Talky gameplay in a ``commentary`` project: no discovery, but the preset found by its
    folder's name still reads its HUD (#1909 review F7)."""
    src = _src(tmp_path, "zonewar/talk.mp4")
    stub_ocr_layer(monkeypatch, [src], COMMENTARY)
    preset = SimpleNamespace(feed={})
    monkeypatch.setattr(pipeline, "load_preset", lambda g, *a: preset if g == "zonewar" else None)
    discovered: list[object] = []
    read: list[object] = []
    monkeypatch.setattr(pipeline, "_discover", lambda *a, **k: discovered.append(a) or {})
    monkeypatch.setattr(
        pipeline, "detect_ocr_events", lambda s, *a, **k: read.append(s) or ([], {})
    )

    with pytest.raises(StopAtVlm):
        pipeline.run_events(tmp_path / "proj", layers=("ocr",), ocr=OcrParams())

    assert read == [src]
    assert not discovered


@pytest.mark.parametrize(("how", "found"), [("game", True), ("fit", False)])
def test_a_key_an_earlier_game_option_recorded_keeps_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, found: bool
) -> None:
    """``--game zonewar`` once on a ``commentary`` project: the next plain run still reaches
    discovery, which reads with the recorded key (#1909 review F8). A key the fit check
    recorded (``fit``) does not make footage gameplay."""
    show = _src(tmp_path, "show.mp4")
    monkeypatch.setattr(
        hud,
        "footage_key",
        lambda p: hud.FootageKey("zonewar", how) if p == str(show.path) else None,
    )
    stub_ocr_layer(monkeypatch, [show], COMMENTARY)
    preset = SimpleNamespace(feed={})
    monkeypatch.setattr(pipeline, "load_preset", lambda g, *a: preset if g == "zonewar" else None)
    got: list[list[object]] = []
    monkeypatch.setattr(pipeline, "_discover", lambda *a, **k: got.append(list(a[1])) or {})
    monkeypatch.setattr(pipeline, "detect_ocr_events", lambda *a, **k: ([], {}))
    with pytest.raises(StopAtVlm):
        pipeline.run_events(tmp_path / "proj", layers=("ocr",), ocr=OcrParams())
    assert got == ([[show]] if found else [])


def test_old_custom_gaming_style_without_style_base_discovers(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project of 0.5.0 or older records no ``style_base``: a custom style based on
    ``gaming`` is found in the style library (#1909 review F9)."""
    (home / "styles").mkdir(parents=True, exist_ok=True)
    (home / "styles" / "mine.json").write_text(
        json.dumps(
            {"schema": 1, "name": "mine", "base": "gaming", "source": "hand", "weights": {}}
        ),
        encoding="utf-8",
    )
    game = _src(tmp_path, "game.mp4")
    assert _discovery_sources(monkeypatch, tmp_path, [game], {"style": "mine"}) == [[game]]


def test_unsure_gameplay_source_in_a_commentary_project_discovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detected as gameplay, but not sure: it is gameplay whatever the project's style
    (#1909 review F10)."""
    game = _src(tmp_path, "game.mp4")
    hl = {**COMMENTARY, "detection": {"sources": [_entry(tmp_path, "game.mp4", "gameplay", True)]}}
    assert _discovery_sources(monkeypatch, tmp_path, [game], hl) == [[game]]


@pytest.mark.parametrize(
    ("settings", "project", "found"),
    [
        ({}, "general", False),
        ({"reranked": {"from": "x"}}, "general", True),
        # a gameplay project reads the HUD of every source, so discovery runs as before
        ({}, "gameplay", True),
    ],
)
def test_funny_moments_on_unsure_general_footage_discovers_only_after_a_rerank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: dict, project: str, found: bool
) -> None:
    """funny-moments planned gameplay layers (HUD OCR, discovery) on any footage: the detection
    picks ``funny`` for every category, so an unsure source that leans to general gets no
    discovery from the style alone; a re-rank by the user still decides."""
    clip = _src(tmp_path, "clip.mp4")
    hl = {
        "style": "funny",
        "style_base": "funny",
        "settings": settings,
        "detection": {
            "emphasis": "funny",
            "category": project,
            "sources": [_entry(tmp_path, "clip.mp4", "general", True)],
        },
    }
    assert _discovery_sources(monkeypatch, tmp_path, [clip], hl) == ([[clip]] if found else [])
