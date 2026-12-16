"""Regression test for #1909: ``cutpoint events`` on a podcast (style ``commentary``) without a
HUD preset ran HUD region discovery, which read the show's logo as announcements."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from cutpoint.events import pipeline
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
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sources: list[SimpleNamespace], hl: dict
) -> list[list[object]]:
    """Run the OCR layer over ``sources`` and return the sources each discovery got."""
    stub_ocr_layer(monkeypatch, sources, hl)
    got: list[list[object]] = []
    monkeypatch.setattr(pipeline, "_discover", lambda *a, **k: got.append(list(a[1])) or {})
    monkeypatch.setattr(pipeline, "detect_ocr_events", lambda *a, **k: ([], {}))
    with pytest.raises(StopAtVlm):
        pipeline.run_events(tmp_path / "proj", layers=("ocr",), ocr=OcrParams())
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
