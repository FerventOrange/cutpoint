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
