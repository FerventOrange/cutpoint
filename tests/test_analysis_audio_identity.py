"""The analysis WAV made from the sound files is the one ffmpeg makes, to the sample (#1978).

Compared on the PCM frames (ffmpeg's WAV header has a LIST chunk), whole: ffmpeg's side is its
filter chain (:func:`extract_audio`'s) run in PyAV's libav on the track files the mix reads,
so no AAC decoder differs between the two. Three cases also compare with
:func:`extract_audio` itself when the ffmpeg CLI decodes the tracks as PyAV does (not ffmpeg
6, which keeps an AAC track's end padding that PyAV's libav takes out), all but the last
:data:`TAIL` samples.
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
    MIX_END,
    MIX_FIRST_PAD,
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
CHANNELS = {"mono": 1, "stereo": 2, "5.1": 6, "7.1": 8}


def _recording(path: Path, tracks: list[dict]) -> Path:
    """An MP4 with an AAC track per ``tracks`` entry (``rate``, ``layout``, ``late`` and
    ``seconds``): a tone in each channel from its first sample, and mid-level noise from 0.5 s,
    so the downmix has rounding ties."""
    args = ["-f", "lavfi", "-i", f"color=c=gray:s=64x64:r=10:d={SECONDS}"]
    maps = ["-map", "0:v"]
    for k, t in enumerate(tracks):
        layout, seconds = t.get("layout", "stereo"), t.get("seconds", SECONDS)
        channels = [
            f"{0.25 - 0.02 * c}*sin(2*PI*{440 + 110 * c}*t+{0.3 * c})"
            f"+0.3*(random({10 * k + c})*2-1)*between(t,0.5,{seconds - 0.5})"
            for c in range(CHANNELS[layout])
        ]
        if t.get("late"):
            args += ["-itsoffset", str(t["late"])]
        source = f"aevalsrc='{'|'.join(channels)}':s={t.get('rate', 48000)}:d={seconds}"
        args += ["-f", "lavfi", "-i", f"{source}:c={layout}"]
        maps += ["-map", f"{k + 1}:a"]
    subprocess.run(
        [find_tool("ffmpeg"), "-y", "-v", "error", *args, *maps, "-c:v", "mpeg4", "-c:a", "aac",
         "-b:a", "192k", str(path)],
        check=True, timeout=120,
    )  # fmt: skip
    return path


def _files(folder: Path, tracks: list[tuple[int, int, int, int]], shift: float) -> sound.Clocked:
    """Sound files of tracks ``(rate, channels, start_sample, samples)``, noise and a tone."""
    made = []
    for k, (rate, channels, start, samples) in enumerate(tracks):
        t = np.arange(samples) / rate
        rng = np.random.default_rng(k)
        data = np.stack(
            [0.25 * np.sin(2 * np.pi * (440 + 110 * c) * t) + rng.uniform(-0.3, 0.3, samples)
             for c in range(channels)], axis=1,
        ).astype("<f4")  # fmt: skip
        file = folder / f"track-{k}.wav"
        file.write_bytes(bytes(sound._HEADER) + data.tobytes())  # only the samples are read
        layout = "mono" if channels == 1 else "stereo"
        made.append(sound.SoundTrack(k, k, "pcm", file, None, rate, channels, layout, start,
                                     samples))  # fmt: skip
    return sound.Clocked(sound.SoundFiles(folder, 0.0, 10.0, tuple(made)), shift)


def _pcm(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.int32)


def _filters(text: str) -> list[tuple[str, str]]:
    """``(name, arguments)`` of the filters of the chain ``text`` (``,a=x,b='y,z'``)."""
    return [(n, a.strip("'")) for n, a in re.findall(r"(\w+)=((?:'[^']*'|[^,])*)", text)]


def _ffmpegs_chain(clocked: sound.Clocked, numbers: list[int]) -> np.ndarray:
    """What :func:`extract_audio`'s filters make of the track files ``numbers``, each frame at
    its place on ffmpeg's clock: one track through :data:`AUDIO_CLOCK`, several each through
    :data:`PCM_MIX_CLOCK` (the first then :data:`MIX_FIRST_PAD`) into ``amix`` and
    :data:`MIX_END`, then 16-bit mono at 16 kHz."""
    import av  # noqa: PLC0415

    g = av.filter.Graph()
    many = len(numbers) > 1

    def chain(first, text):
        for name, args in _filters(text):
            node = g.add(name, args)
            first.link_to(node)
            first = node
        return first

    if many:
        mixer = g.add("amix", re.search(r"amix=([^,\[]+)", clocked_mix(numbers))[1])
    feeds = []
    last = None
    for j, i in enumerate(numbers):
        t = clocked.files.tracks[i]
        assert t.file is not None
        data = np.fromfile(t.file, "<f4", offset=sound._HEADER).reshape(-1, t.channels)
        buf = g.add_abuffer(
            sample_rate=t.rate, format="flt", layout=t.layout, time_base=Fraction(1, t.rate)
        )
        last = chain(buf, "," + (PCM_MIX_CLOCK if many else AUDIO_CLOCK))
        if many:
            chain(last, MIX_FIRST_PAD if j == 0 else "").link_to(mixer, 0, j)
        feeds.append((buf, t, data, t.start_sample + round(clocked.shift * t.rate)))
    if many:
        last = chain(mixer, MIX_END)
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
        for j, (buf, t, data, first) in enumerate(feeds):  # in frames of 1024, as AAC's
            upto = max(0, round(step / 10 * t.rate) - max(first, 0))
            upto = min(len(data), -(-upto // 1024) * 1024)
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


def _where(ours: np.ndarray, theirs: np.ndarray, n: int) -> str:
    """Where ``ours`` and ``theirs`` differ in their first ``n`` samples, for the message."""
    at = np.nonzero(ours[:n] != theirs[:n])[0]
    first = ", ".join(f"{i} ({i - len(ours)}): {ours[i]} vs {theirs[i]}" for i in at[:8])
    return f"lengths {len(ours)} vs {len(theirs)}, {len(at)} differ; index (from end): {first}"


def _cli_agrees(src: Path, clocked: sound.Clocked, i: int, *, ends: bool) -> int:
    """In how many samples the ffmpeg CLI's decode of track ``i`` differs from its file;
    ``ends``: the samples one of them has more counted too (ffmpeg 6 keeps an AAC track's end
    padding, which is inside a mix when another track goes on)."""
    t = clocked.files.tracks[i]
    assert t.file is not None
    raw = subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-i", str(src), "-map", f"0:a:{i}",
         "-c:a", "pcm_f32le", "-f", "f32le", "-"],
        check=True, capture_output=True, timeout=120,
    ).stdout  # fmt: skip
    theirs = np.frombuffer(raw, "<f4").reshape(-1, t.channels)
    ours = np.fromfile(t.file, "<f4", offset=sound._HEADER).reshape(-1, t.channels)
    n = min(len(ours), len(theirs))
    more = abs(len(theirs) - len(ours)) if ends else 0
    return int(np.count_nonzero(ours[:n] != theirs[:n])) + more


LENGTHS = [(r, 2 * r + extra) for r in (44100, 32000, 22050) for extra in (1, 147, 293, 440)]


@pytest.mark.parametrize(
    ("tracks", "numbers"),
    [
        pytest.param([{}], [0], id="stereo"),
        pytest.param([{"layout": "mono"}], [0], id="mono"),
        pytest.param([{"layout": "5.1"}], [0], id="5.1"),
        pytest.param([{"layout": "7.1"}], [0], id="7.1"),
        pytest.param([{"rate": 44100}], [0], id="44.1 kHz"),
        pytest.param([{}, {"late": 0.5}], [1], id="late track"),
        pytest.param([{}, {"late": 0.5}], [0, 1], id="two tracks, one late"),
        pytest.param([{}, {"seconds": 3}], [0, 1], id="a track ending early"),
        pytest.param([{}, {"layout": "mono"}, {"late": 0.5}], [0, 1, 2], id="three tracks"),
        pytest.param([{"rate": 44100}, {"layout": "mono"}], [0, 1], id="44.1 + 48 kHz"),
        pytest.param([{}, {"rate": 44100, "late": 0.3127}], [0, 1], id="48 + 44.1 kHz late"),
        # sound files as made of other containers: (rate, channels, start sample, samples)
        pytest.param([(48000, 2, 24, 96000)], [0], id="0.5 ms late"),
        pytest.param([(48000, 2, 0, 96000), (48000, 2, 24, 96000)], [0, 1], id="mix 0.5 ms late"),
        pytest.param([(48000, 2, -48, 96000)], [0], id="1 ms early"),
        pytest.param([(44100, 1, 1023, 88200)], [0], id="44.1 kHz 23.2 ms late"),
        pytest.param([(48000, 2, 0, 96000), (32000, 2, 9600, 64000)], [0, 1], id="mix 32 kHz late"),
        pytest.param([(r, 2, 0, n) for r, n in LENGTHS], None, id="lengths off the 16 kHz grid"),
    ],
)
def test_the_analysis_audio_from_the_sound_files_is_ffmpegs_to_the_sample(
    tmp_path, tracks, numbers
):
    """#1978: the analysis audio made from the sound files differed from ffmpeg's in a few
    samples per minute: a start-up at the head (its resampler ran in on silence before the
    first sample, ffmpeg's starts on it) and ±1 on rounding ties (its downmix was scaled a hair
    under ffmpeg's 0.5), and a mix was resampled track by track, not once after the sum; a
    track starting less than 1 ms off 0 was not put at 0 as ffmpeg puts it, a late one off
    ffmpeg's grid of input samples, and the length was not ffmpeg's; the transcript followed.
    Now it is ffmpeg's, sample for sample."""
    if isinstance(tracks[0], tuple):
        clocked = _files(tmp_path, tracks, 0.0)
        src = None
    else:
        src = _recording(tmp_path / "a.mp4", tracks)
        assert sound.ensure(src) is not None
        clocked = sound.usable(src, probe(src))
        assert clocked is not None
    reads = [[i] for i in range(len(tracks))] if numbers is None else [numbers]

    for read in reads:
        sound.write_mix(clocked, read, tmp_path / "mix.wav")

        ours = _pcm(tmp_path / "mix.wav")
        theirs = _ffmpegs_chain(clocked, read)
        n = min(len(ours), len(theirs))
        where = _where(ours, theirs, n)
        assert len(ours) == len(theirs), where
        assert np.count_nonzero(ours[:n] != theirs[:n]) == 0, where
    if src is None or tracks not in (
        [{}],
        [{}, {"late": 0.5}],
        [{"rate": 44100}, {"layout": "mono"}],
        [{"layout": "7.1"}],
    ):
        return
    # end to end, when the ffmpeg CLI decodes the AAC as PyAV's libav does
    differ = sum(_cli_agrees(src, clocked, i, ends=len(numbers) > 1) for i in numbers)
    if differ:
        pytest.skip(f"the ffmpeg CLI decodes the AAC tracks otherwise than PyAV ({differ} samples)")
    extract_audio(src, tmp_path / "ffmpeg.wav", probe(src), tracks=numbers)
    cli = _pcm(tmp_path / "ffmpeg.wav")
    n = min(len(ours), len(cli)) - TAIL
    assert np.count_nonzero(ours[:n] != cli[:n]) == 0, _where(ours, cli, n)
