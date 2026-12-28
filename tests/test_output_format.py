"""Output size of a non-vertical export (#1381): orientation by footage share, short side
capped at 1080."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from conftest import media_info
from cutpoint import clips, encode
from cutpoint.encode import OutputFormat, choose_format, read_rate, track_timescale
from cutpoint.ffmpeg_utils import VideoEncoder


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


def test_mixed_rates_export_at_30_or_60():
    """The rate of mixed sources is as before #2186 (the whole rule: test_export_rate_rule)."""
    assert choose_format([_src(1920, 1080, fps=60), _src(1080, 1920)], False).fps == 60
    assert choose_format([_src(1920, 1080, fps=25), _src(1080, 1920)], False).fps == 30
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


@pytest.mark.parametrize(
    ("fps", "timescale"),
    [
        (Fraction(24000, 1001), 24000),  # 3753.75 ticks a frame at 90 kHz
        (24, 90000),
        (25, 90000),
        (Fraction(30000, 1001), 90000),  # 3003 ticks
        (30, 90000),
        (48, 90000),
        (50, 90000),
        (Fraction(60000, 1001), 60000),  # 1501.5 ticks
        (60, 90000),
        (Fraction(120), 90000),
        (15, 90000),
    ],
)
def test_the_clip_time_scale_holds_a_whole_number_of_ticks_a_frame(fps, timescale):
    """#2186: one time base with numerator 1 and every frame one whole step apart is what the
    quick crossfade of ``assemble`` needs; clips at 24 to 60 fps keep the 90 kHz of before."""
    assert track_timescale(fps) == timescale
    assert (timescale / Fraction(fps)).denominator == 1


@pytest.mark.parametrize(
    ("fps", "written"),
    [
        (30, 30),
        (Fraction(60), 60),
        (Fraction(24000, 1001), "24000/1001"),
        (Fraction(30000, 1001), "30000/1001"),
        (Fraction(60000, 1001), "60000/1001"),
    ],
)
def test_the_manifest_rate_is_the_int_of_before_or_n_over_d(fps, written):
    """#2186: manifest.json (and so ``extend --reuse``'s format check) holds 30 as before."""
    text = json.dumps({"fps": OutputFormat(1920, 1080, fps).rate})
    assert text == json.dumps({"fps": written})
    back = read_rate(json.loads(text)["fps"])
    assert back == fps and isinstance(back, int) == (Fraction(fps).denominator == 1)
    assert OutputFormat(1, 1, back).rate == written


@pytest.mark.parametrize("written", [1, 30, 60, 1000, "24000/1001", "30000/1001", "60000/1001"])
def test_read_rate_reads_what_rate_json_writes(written):
    assert encode.rate_json(read_rate(written)) == written


@pytest.mark.parametrize(
    "bad",
    [
        "abc", "30/0", 0, "-25", True, False, None, 29.97, 30.0, "29.97", "1e2", "1e400",
        " 30 ", "30 ", "30_000/1001", "3_0", "30", "0/1", "-30", -30, 1001, "30/1",
        "60000/1000", "+30/1", "30000/1001 ", "030/1", "2002000/1001", "", [], [30], {},
    ],
)  # fmt: skip
def test_a_bad_manifest_rate_is_a_value_error(bad):
    """Only what ``rate_json`` writes is a rate: a whole int, or a reduced ``"n/d"`` that is not
    whole ("30/1" is never written), up to 1000 fps."""
    with pytest.raises(ValueError, match="not a frame rate"):
        read_rate(bad)


@pytest.mark.parametrize(
    ("fps", "vf", "timescale"),
    [
        (30, "fps=30,", "90000"),
        (60, "fps=60,", "90000"),
        (Fraction(30), "fps=30,", "90000"),
        (Fraction(60000, 1001), "fps=60000/1001,", "60000"),
    ],
)
def test_the_clip_command_writes_the_rate_and_its_time_scale(monkeypatch, fps, vf, timescale):
    """At 30 and 60 fps the clip command is that of before #2186 (``fps=30``, 90 kHz)."""
    calls: list[list[str]] = []
    monkeypatch.setattr(encode, "_run_watched", lambda args, *_a, **_k: calls.append(args) or "")
    info = media_info(color_transfer="bt709", color_primaries="bt709", color_space="bt709")
    fmt = OutputFormat(1920, 1080, fps)
    encode._encode(VideoEncoder("cpu", None), info.path, info, 1.0, 5.0, Path("o.mp4"), fmt,
                   False, None, 0.0)  # fmt: skip
    args = calls[0]
    assert args[args.index("-filter_complex") + 1].startswith(f"[0:V:0]{vf}scale=1920:1080:")
    assert args[args.index("-video_track_timescale") + 1] == timescale
