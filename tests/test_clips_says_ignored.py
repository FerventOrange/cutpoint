"""``clips`` says when a 360 clip in the export makes it ignore ``--size`` or a crop."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from conftest import media_info, write
from cutpoint import clips
from cutpoint.boundaries import SpeechSettings
from cutpoint.events.tails import EventTailSettings
from cutpoint.pano.render import Format360
from cutpoint.tail import TailSettings

SIZE_LINE = "--size ignored: this export has 360 clips (%dx%d)"


class Pano:
    """The 360 exporter as ``_export_format`` and ``plan_clips`` see it."""

    def __init__(self, handled: tuple[str, ...], vertical: bool = False):
        self.handled = handled
        self.fmt = Format360(1080, 1920) if vertical else Format360()

    def handles(self, source: str) -> bool:
        return source in self.handled


def _infos(*names: str):
    return {n: media_info(Path(n), 60.0, width=1920, height=1080) for n in names}


def _lines(caplog, text: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


def _format(caplog, pano, size, vertical=False, names=("a.mp4", "b.lrv")):
    caplog.set_level(logging.INFO, logger="cutpoint")
    return clips._export_format(_infos(*names), pano, vertical, size)


def test_size_line_once_when_a_size_was_given_and_a_360_source_is_handled(caplog):
    fmt = _format(caplog, Pano(("b.lrv",)), (1280, 720))
    assert (fmt.width, fmt.height) == (1920, 1080)
    assert _lines(caplog, "--size ignored") == [SIZE_LINE % (1920, 1080)]


def test_size_line_names_the_vertical_size(caplog):
    fmt = _format(caplog, Pano(("b.lrv",), vertical=True), (1280, 720), vertical=True)
    assert (fmt.width, fmt.height) == (1080, 1920)
    assert _lines(caplog, "--size ignored") == []  # --vertical already ignores --size


@pytest.mark.parametrize(
    ("pano", "size"),
    [
        (Pano(("b.lrv",)), None),  # no size given
        (None, (1280, 720)),  # no 360 source
        (Pano(("b.lrv",)), (1920, 1080)),  # equals the 360 size: nothing is ignored
    ],
    ids=["no-size", "no-360", "same-size"],
)
def test_no_size_line(caplog, pano, size):
    _format(caplog, pano, size)
    assert _lines(caplog, "--size ignored") == []


def _plan(tmp_path: Path, moments, pano, crop=None):
    src = {n: write(tmp_path / n) for n in ("flat.mp4", "VID_001.lrv")}
    ordered = [
        {"id": f"h{i}", "source": str(src[n]), "start": 4.0, "end": 9.0, "score": 1, **extra}
        for i, (n, extra) in enumerate(moments)
    ]
    return clips.plan_clips(
        ordered, tmp_path,
        io_paths={str(p): p for p in src.values()},
        infos={str(p): media_info(duration=60.0) for p in src.values()},
        tail=TailSettings(enabled=False), events=None,
        event_settings=EventTailSettings(enabled=False), speech=SpeechSettings(enabled=False),
        crop=crop, pano=pano,
    )  # fmt: skip


def _pano(tmp_path: Path) -> Pano:
    return Pano((str(tmp_path / "VID_001.lrv"),))


def test_crop_line_for_a_360_clip_with_its_own_crop_or_cli_crop(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="cutpoint")
    plans = _plan(tmp_path, [("VID_001.lrv", {"crop": "100:100:0:0"})], _pano(tmp_path))
    assert _lines(caplog, "crop ignored") == [
        f"{plans[0].name}: crop ignored (360 clips are not cropped)"
    ]
    caplog.clear()
    plans = _plan(tmp_path, [("VID_001.lrv", {})], _pano(tmp_path), crop="auto")
    assert len(_lines(caplog, "crop ignored")) == 1
    assert plans[0].crop is None and plans[0].crop_source == "360"


def test_no_crop_line_without_a_crop_or_for_a_flat_clip(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="cutpoint")
    _plan(tmp_path, [("VID_001.lrv", {})], _pano(tmp_path))  # nothing asked
    _plan(tmp_path, [("VID_001.lrv", {"crop": "none"})], _pano(tmp_path), crop="none")
    _plan(tmp_path, [("flat.mp4", {"crop": "100:100:0:0"})], _pano(tmp_path))  # flat clip
    assert _lines(caplog, "crop ignored") == []
