"""Output size of a non-vertical export (#1381): orientation by footage share, short side
capped at 1080."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from conftest import media_info
from cutpoint import clips
from cutpoint.encode import OutputFormat, choose_format


def _src(w: int, h: int, duration: float = 100.0, fps: int = 30):
    return media_info(Path(f"{w}x{h}.mp4"), duration, width=w, height=h, fps=Fraction(fps))


def _size(fmt: OutputFormat) -> tuple[int, int]:
    return fmt.width, fmt.height


@pytest.mark.parametrize(
    ("w", "h", "expected"),
    [
        (1080, 1920, (1080, 1920)),
        (2160, 3840, (1080, 1920)),
        (720, 1280, (720, 1280)),
        (1920, 1080, (1920, 1080)),
        (3840, 2160, (1920, 1080)),
        (1280, 720, (1280, 720)),
    ],
)
def test_single_source(w, h, expected):
    assert _size(choose_format([_src(w, h)], False)) == expected


def test_mixed_landscape_majority_by_weight():
    infos = [_src(1920, 1080, 10), _src(1080, 1920, 1000)]
    assert _size(choose_format(infos, False, [60.0, 20.0])) == (1920, 1080)


def test_mixed_portrait_majority_by_weight():
    infos = [_src(1920, 1080, 1000), _src(1080, 1920, 10)]
    assert _size(choose_format(infos, False, [20.0, 60.0])) == (1080, 1920)


def test_tie_goes_to_landscape():
    infos = [_src(1080, 1920), _src(1920, 1080)]
    assert _size(choose_format(infos, False, [30.0, 30.0])) == (1920, 1080)


def test_square_counts_as_landscape():
    assert _size(choose_format([_src(1080, 1080)], False)) == (1080, 1080)


def test_weights_default_to_durations():
    assert _size(choose_format([_src(1920, 1080, 10), _src(1080, 1920, 50)], False)) == (1080, 1920)
    assert _size(choose_format([_src(1920, 1080, 50), _src(1080, 1920, 10)], False)) == (1920, 1080)


def test_portrait_only_with_no_weight_still_gives_a_size():
    assert _size(choose_format([_src(1080, 1920, 0)], False)) == (1080, 1920)
    assert _size(choose_format([_src(1080, 1920)], False, [0.0])) == (1080, 1920)


def test_reference_is_largest_of_the_orientation():
    infos = [_src(1280, 720, 10), _src(3840, 2160, 10), _src(2160, 3840, 1)]
    assert _size(choose_format(infos, False)) == (1920, 1080)


def test_vertical_unchanged():
    infos = [_src(1920, 1080, 100), _src(1280, 720, 100)]
    assert _size(choose_format(infos, True)) == (1080, 1920)


def test_fps_rule_unchanged():
    assert choose_format([_src(1920, 1080, fps=60), _src(1080, 1920)], False).fps == 60
    assert choose_format([_src(1920, 1080)], False).fps == 30


def test_export_format_weighs_by_moment_length_not_file_duration():
    land, port = "/v/land.mp4", "/v/port.mp4"
    infos = {land: _src(1920, 1080, 10), port: _src(1080, 1920, 5000)}
    moments = [
        {"source": land, "start": 0.0, "end": 20.0},
        {"source": land, "start": 30.0, "end": 50.0},
        {"source": port, "start": 0.0, "end": 15.0},
    ]
    assert _size(clips._export_format(infos, None, False, None, moments)) == (1920, 1080)
    # without moments the (long) portrait file wins by duration
    assert _size(clips._export_format(infos, None, False, None)) == (1080, 1920)
    moments[2]["end"] = 100.0
    assert _size(clips._export_format(infos, None, False, None, moments)) == (1080, 1920)
