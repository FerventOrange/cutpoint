"""cutpoint.envelope: the peak level per bucket, folded from a stream of PCM."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from cutpoint import audio_tracks, cache, envelope


def pcm(values: list[float]) -> bytes:
    """16-bit PCM of ``values`` (-1 to 1), each held for one bucket of ``PER_BUCKET`` samples."""
    return b"".join(
        np.full(envelope.PER_BUCKET, round(v * 32767), dtype="<i2").tobytes() for v in values
    )


def test_one_peak_per_bucket_whatever_the_read_size() -> None:
    data = pcm([0.0, 0.5, -1.0, 0.25])
    peaks = envelope.read_peaks(io.BytesIO(data))
    assert np.allclose(peaks, [0.0, 0.5, 1.0, 0.25], atol=1e-3)
    assert np.allclose(envelope.read_peaks(io.BytesIO(data + b"\x00")), peaks)  # a stray byte


def test_a_short_last_bucket_and_empty_input() -> None:
    peaks = envelope.read_peaks(io.BytesIO(pcm([0.5]) + pcm([0.8])[:20]))
    assert len(peaks) == 2
    assert np.allclose(peaks, [0.5, 0.8], atol=1e-3)
    assert len(envelope.read_peaks(io.BytesIO(b""))) == 0


def test_shrink_merges_neighbours_by_their_maximum_up_to_the_cap() -> None:
    small = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    assert envelope.shrink(small) == (envelope.BASE_S, [0.1, 0.2, 0.3])
    big = np.zeros(envelope.MAX_POINTS * 2 + 1, dtype=np.float32)
    big[5] = 0.7
    step, values = envelope.shrink(big)
    assert step == 0.15
    assert len(values) == envelope.MAX_POINTS * 2 // 3 + 1
    assert values[1] == 0.7 and max(values[2:]) == 0.0


@pytest.mark.parametrize(
    ("record", "want"),
    [
        ({"analysis": [0, 2]}, (0, 2)),
        ({"analysis": [0, 1, 2]}, (0, 1, 2)),
        ({}, (0, 1, 2)),  # not analysed (or no track left out)
        ({"analysis": [0, 3]}, (0, 1, 2)),  # a track the recording does not have
        ({"analysis": [0, 2], "streams": 2}, (0, 1, 2)),  # made for another recording
        ({"analysis": [0, 2], "version": 1}, (0, 1, 2)),  # another comparison
        (None, (0, 1, 2)),  # no record
        ("unreadable", (0, 1, 2)),
    ],
    ids=["copy", "no copy", "not analysed", "bad track", "streams", "version", "none", "garbage"],
)
def test_the_preview_and_waveform_tracks_are_those_of_the_analysis(tmp_path: Path, record, want):
    """A copied track played twice in the preview and counted twice in the waveform; they take
    the tracks the analysis recorded, and every track when there is no usable record."""
    src = tmp_path / "a.mkv"
    src.write_bytes(b"x")
    file = cache.source_folder(src) / audio_tracks.TRACKS_CACHE
    file.parent.mkdir(parents=True, exist_ok=True)
    if record == "unreadable":
        file.write_text("{not json")
    elif record is not None:
        base = {"version": audio_tracks.TRACKS_CACHE_VERSION, "streams": 3, "tracks": [0, 1, 2]}
        file.write_text(json.dumps({**base, **record}))
    assert envelope.recorded_tracks(src, 3) == want
    assert envelope.recorded_tracks(src, 1) == (0,)


def test_the_waveform_mixes_the_recorded_tracks(tmp_path: Path, monkeypatch):
    """The waveform's child mixes the tracks of the analysis, not every track."""
    src = tmp_path / "a.mkv"
    src.write_bytes(b"x")
    cache.source_dir(src)
    cache.save_json(
        cache.source_folder(src) / audio_tracks.TRACKS_CACHE,
        {"version": audio_tracks.TRACKS_CACHE_VERSION, "streams": 3, "tracks": [0, 1, 2],
         "analysis": [0, 2]},
    )  # fmt: skip
    asked = []

    def blocks(clocked, numbers, rate):
        asked.append(tuple(numbers))
        return (b for b in ())

    monkeypatch.setattr(envelope, "usable_files", lambda s, t: object())
    monkeypatch.setattr(envelope.sound, "mix_blocks", blocks)
    envelope.write_files_pcm(src, 3, io.BytesIO())
    assert asked == [(0, 2)]


def test_the_waveform_read_from_the_recording_mixes_the_chosen_tracks():
    """No sound files: the ffmpeg command takes the picks; one of several is mapped, not mixed."""
    two = envelope.ffmpeg_args("S", 3, picks=(0, 2))
    assert "amix=inputs=2:" in two[8] and "[0:a:1]" not in two[8] and "[0:a:2]" in two[8]
    one = envelope.ffmpeg_args("S", 3, picks=(1,))
    assert one[6:10] == ["-vn", "-map", "0:a:1", "-af"] and "-filter_complex" not in one
