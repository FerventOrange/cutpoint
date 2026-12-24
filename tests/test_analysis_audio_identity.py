"""The analysis WAV made from the sound files is the one ffmpeg makes, to the sample (#1978).

Compared on the PCM frames (ffmpeg's WAV header has a LIST chunk), all but the last
:data:`TAIL` samples: where a track's last frame ends, ffmpeg 6 keeps the AAC end padding that
PyAV's libav takes out. ffmpeg's side is its filter chain (:func:`extract_audio`'s) run in
PyAV's libav on the track files the mix reads, so no AAC decoder differs between the two; the
stereo case also compares with :func:`extract_audio` itself when the ffmpeg CLI decodes the
track as PyAV does.
"""

from __future__ import annotations

import re
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import ffmpeg_found
from cutpoint import sound
from cutpoint.ffmpeg_utils import (
    AUDIO_CLOCK,
    PCM_MIX_CLOCK,
    clocked_mix,
    extract_audio,
    find_tool,
    probe,
)

pytestmark = [
    pytest.mark.ffmpeg,
    pytest.mark.skipif(not ffmpeg_found(), reason="ffmpeg not found"),
]
TAIL = 32
SECONDS = 6
CHANNELS = {"mono": 1, "stereo": 2}


def _recording(path: Path, tracks: list[dict]) -> Path:
    """An MP4 with an AAC track per ``tracks`` entry (``rate``, ``layout``, ``late`` s): a tone
    in each channel from its first sample, and mid-level noise from 0.5 s, so the downmix has
    rounding ties."""
    args = ["-f", "lavfi", "-i", f"color=c=gray:s=64x64:r=10:d={SECONDS}"]
    maps = ["-map", "0:v"]
    for k, t in enumerate(tracks):
        layout = t.get("layout", "stereo")
        channels = [
            f"{0.25 - 0.02 * c}*sin(2*PI*{440 + 110 * c}*t+{0.3 * c})"
            f"+0.3*(random({10 * k + c})*2-1)*between(t,0.5,{SECONDS - 0.5})"
            for c in range(CHANNELS[layout])
        ]
        if t.get("late"):
            args += ["-itsoffset", str(t["late"])]
        source = f"aevalsrc='{'|'.join(channels)}':s={t.get('rate', 48000)}:d={SECONDS}"
        args += ["-f", "lavfi", "-i", f"{source}:c={layout}"]
        maps += ["-map", f"{k + 1}:a"]
    subprocess.run(
        [find_tool("ffmpeg"), "-y", "-v", "error", *args, *maps, "-c:v", "mpeg4", "-c:a", "aac",
         "-b:a", "192k", str(path)],
        check=True, timeout=120,
    )  # fmt: skip
    return path


def _pcm(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.int32)


def _ffmpegs_chain(clocked: sound.Clocked, numbers: list[int]) -> np.ndarray:
    """What :func:`extract_audio`'s filters make of the track files ``numbers``, each frame at
    its place on ffmpeg's clock: one track through :data:`AUDIO_CLOCK`, several each through
    :data:`PCM_MIX_CLOCK` into ``amix``, then 16-bit mono at 16 kHz (the pads that keep a
    mix's end are left out: the end is not compared)."""
    import av  # noqa: PLC0415

    g = av.filter.Graph()
    many = len(numbers) > 1
    if many:
        mixer = g.add("amix", re.search(r"amix=([^,\[]+)", clocked_mix(numbers))[1])
    feeds = []
    for j, i in enumerate(numbers):
        t = clocked.files.tracks[i]
        assert t.file is not None
        data = np.fromfile(t.file, "<f4", offset=sound._HEADER).reshape(-1, t.channels)
        buf = g.add_abuffer(
            sample_rate=t.rate, format="flt", layout=t.layout, time_base=Fraction(1, t.rate)
        )
        clock = g.add("aresample", (PCM_MIX_CLOCK if many else AUDIO_CLOCK).split("=", 1)[1])
        buf.link_to(clock)
        if many:
            clock.link_to(mixer, 0, j)
        feeds.append((buf, t, data, t.start_sample + round(clocked.shift * t.rate)))
    last = mixer if many else clock
    out = g.add("aformat", "sample_fmts=s16:sample_rates=16000:channel_layouts=mono")
    sink = g.add("abuffersink")
    last.link_to(out)
    out.link_to(sink)
    g.configure()
    got = []

    def pull() -> None:
        while True:
            try:
                got.append(sink.pull().to_ndarray().reshape(-1))
            except (av.error.BlockingIOError, av.error.EOFError, EOFError):
                return

    done = [0] * len(feeds)
    for step in range(1, 10 * SECONDS + 20):  # 0.1 s of every track at a time, in time order
        for j, (buf, t, data, first) in enumerate(feeds):
            upto = min(len(data), max(0, round(step / 10 * t.rate) - first))
            while done[j] < upto:
                m = min(1024, upto - done[j])
                block = np.ascontiguousarray(data[done[j] : done[j] + m]).reshape(1, -1)
                frame = av.AudioFrame.from_ndarray(block, "flt", t.layout)
                frame.sample_rate, frame.time_base = t.rate, Fraction(1, t.rate)
                frame.pts = first + done[j]
                buf.push(frame)
                done[j] += m
                if done[j] == len(data):
                    buf.push(None)
            pull()
    return np.concatenate(got).astype(np.int32)


def _cli_agrees(src: Path, clocked: sound.Clocked, i: int) -> int:
    """In how many samples the ffmpeg CLI's decode of track ``i`` differs from its file."""
    t = clocked.files.tracks[i]
    assert t.file is not None
    raw = subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-i", str(src), "-map", f"0:a:{i}",
         "-c:a", "pcm_f32le", "-f", "f32le", "-"],
        check=True, capture_output=True, timeout=120,
    ).stdout  # fmt: skip
    theirs = np.frombuffer(raw, "<f4").reshape(-1, t.channels)
    ours = np.fromfile(t.file, "<f4", offset=sound._HEADER).reshape(-1, t.channels)
    first = t.start_sample + round(clocked.shift * t.rate)
    n = min(len(ours), len(theirs) - first)
    return int(np.count_nonzero(ours[:n] != theirs[first : first + n]))


@pytest.mark.parametrize(
    ("tracks", "numbers"),
    [
        pytest.param([{}], [0], id="stereo"),
        pytest.param([{"layout": "mono"}], [0], id="mono"),
        pytest.param([{"rate": 44100}], [0], id="44.1 kHz"),
        pytest.param([{}, {"late": 0.5}], [1], id="late track"),
        pytest.param([{}, {"late": 0.5}], [0, 1], id="two tracks, one late"),
        pytest.param([{"rate": 44100}, {"layout": "mono"}], [0, 1], id="44.1 + 48 kHz"),
    ],
)
def test_the_analysis_audio_from_the_sound_files_is_ffmpegs_to_the_sample(
    tmp_path, tracks, numbers
):
    """#1978: the analysis audio made from the sound files differed from ffmpeg's in a few
    samples per minute: a start-up at the head (its resampler ran in on silence before the
    first sample, ffmpeg's starts on it) and ±1 on rounding ties (its downmix was scaled a hair
    under ffmpeg's 0.5), and a mix was resampled track by track, not once after the sum; the
    transcript followed. Now it is ffmpeg's, sample for sample."""
    src = _recording(tmp_path / "a.mp4", tracks)
    info = probe(src)
    assert sound.ensure(src) is not None
    clocked = sound.usable(src, info)
    assert clocked is not None

    sound.write_mix(clocked, numbers, tmp_path / "mix.wav")

    ours = _pcm(tmp_path / "mix.wav")
    theirs = _ffmpegs_chain(clocked, numbers)
    n = min(len(ours), len(theirs)) - TAIL
    assert n > (SECONDS - 1) * sound.MIX_RATE
    assert np.count_nonzero(ours[:n] != theirs[:n]) == 0
    if tracks != [{}]:
        return
    # the stereo case end to end, when the ffmpeg CLI decodes the AAC as PyAV's libav does
    differ = _cli_agrees(src, clocked, 0)
    if differ:
        pytest.skip(f"the ffmpeg CLI decodes the AAC track otherwise than PyAV ({differ} samples)")
    extract_audio(src, tmp_path / "ffmpeg.wav", info, tracks=numbers)
    cli = _pcm(tmp_path / "ffmpeg.wav")
    n = min(len(ours), len(cli)) - TAIL
    assert np.count_nonzero(ours[:n] != cli[:n]) == 0
