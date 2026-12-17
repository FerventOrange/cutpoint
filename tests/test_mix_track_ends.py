"""The mix of several audio tracks holds all their sound, whatever the order they end or start in
(#1917): ffmpeg 6.1's ``amix`` dropped the rest of its first input once the file ended, and
``afade`` silenced every frame after the first track's end. Each track is a tone of its own, so
the tests tell which track sounds in which half second."""

from __future__ import annotations

import dataclasses
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from conftest import media_info, needs_ffmpeg, patch_ui
from cutpoint import analyze, cache, encode, envelope, ffmpeg_utils, track_copy, ui
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import decode_pcm, find_tool, mix_apart, mix_cut, probe
from cutpoint.track_copy import tracks_apart
from cutpoint.ui.media import proxy_args

LENGTH = 12.0  # of every file (s)
TONES = (440, 1000, 2300)  # Hz, one per track
LEVEL = 0.125  # peak of ffmpeg's ``sine``
CLIP_LEVEL = LEVEL / 2**0.5  # in a stereo clip, as ffmpeg puts a mono track in both channels
SR = 16000
STEP = 0.5  # windows compared (s)
CLIP = (5.0, 8.0)
FMT = encode.OutputFormat(64, 48, 25)
Spans = tuple[tuple[float, float], ...]  # (start, end) of each track (s)


def _ends(*ends: float) -> Spans:
    return tuple((0.0, e) for e in ends)


SPANS: dict[str, Spans] = {
    "second ends in the clip": _ends(12, 6),
    "first ends in the clip": _ends(6, 12),
    "second ends before the clip": _ends(12, 4),
    "first ends before the clip": _ends(4, 12),
    "second ends after the clip": _ends(12, 10),
    "first ends after the clip": _ends(10, 12),
    "long, short, long": _ends(12, 4, 12),
    "ever shorter": _ends(12, 8, 4),
    "ever longer": _ends(4, 8, 12),
    "short, long, middle": _ends(4, 12, 8),
    "middle, short, long": _ends(8, 4, 12),
    "second starts in the clip": ((0, 12), (6.5, 12)),
    "first starts in the clip": ((6.5, 12), (0, 12)),
    "first starts after the second ended": ((6.5, 12), (0, 5.5)),
    "second starts after the first ended": ((0, 5.5), (6.5, 12)),
    "second only in the clip": ((0, 12), (6, 7)),
    "all end before the file": _ends(7, 6),
    "equal": _ends(12, 12),
}


def _make(out: Path, spans: Spans, length: float = LENGTH) -> Path:
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"testsrc=size=64x48:rate=25:duration={length}"]
    for tone, (start, end) in zip(TONES, spans, strict=False):
        args += ["-itsoffset", str(start)]
        args += ["-f", "lavfi", "-i", f"sine=f={tone}:d={end - start}:sample_rate=48000"]
    args += [a for i in range(len(spans) + 1) for a in ("-map", str(i))]
    codec = "pcm_s16le" if out.suffix == ".mov" else "aac"
    args += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", codec]
    subprocess.run([*args, str(out)], check=True)
    return out


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """``source(spans, ext)``: the generated file, made once."""
    folder = tmp_path_factory.mktemp("track-ends")
    made: dict[tuple[Spans, str], Path] = {}

    def get(spans: Spans, ext: str = "mov") -> Path:
        key = (spans, ext)
        if key not in made:
            made[key] = _make(folder / f"{len(made)}.{ext}", spans)
        return made[key]

    return get


def _check(
    pcm: np.ndarray,
    spans: Spans,
    start: float = 0.0,
    end: float = LENGTH,
    fade: float = 0.0,
    level: float = LEVEL,
) -> None:
    """Every track sounds in ``pcm`` (``start``-``end`` of the source) where it has sound, at its
    level and its place in time (the phase of its tone), and nowhere else."""
    x = pcm.astype(np.float64) / 32768
    wrong = []
    for tone, (a, b) in zip(TONES, spans, strict=False):
        for t in np.arange(start, end, STEP):
            lo, hi = t + 0.05, t + STEP - 0.05  # off the edges: coded tones start softly
            if any(lo - 0.06 < e < hi + 0.06 for e in (a, b)):
                continue
            if fade and (lo < start + fade or hi > min(end, max(e for _, e in spans)) - fade):
                continue
            at = np.arange(round((lo - start) * SR), round((hi - start) * SR))
            seg = x[at[0] : at[-1] + 1]
            seg = np.pad(seg, (0, len(at) - len(seg)))  # the mix may end with its last track
            turn = np.exp(-2j * np.pi * tone * (at / SR + start - a))
            got = 2j * np.mean(seg * turn)  # a sine from ``a`` on gives its level, real
            want = level if a <= lo and hi <= b else 0.0
            if abs(got - want) > 0.2 * level:
                wrong.append((tone, float(t), complex(np.round(got, 3)), want))
    assert wrong == []


def _every_track(monkeypatch) -> None:
    """Clips mix every track: which ones are copies is not looked at here."""
    monkeypatch.setattr(encode, "export_tracks", lambda _src, n, *_a, **_k: tuple(range(n)))


# --- the sound of every track -------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("spans", SPANS.values(), ids=SPANS)
def test_the_analysis_audio_holds_every_track_to_its_end(source, tmp_path, spans):
    src, wav = source(spans), tmp_path / "audio16k.wav"
    info = probe(src)

    ffmpeg_utils.extract_audio(src, wav, info, tracks=range(len(spans)))

    last = max(end for _, end in spans)
    assert ffmpeg_utils.wav_duration(wav) == pytest.approx(last, abs=0.001)
    _check(decode_pcm(wav, sr=SR), spans)


@needs_ffmpeg
@pytest.mark.parametrize("fade", [0.0, 0.1], ids=["no fades", "fades"])
@pytest.mark.parametrize("spans", SPANS.values(), ids=SPANS)
def test_a_clip_holds_every_track(source, tmp_path, monkeypatch, spans, fade):
    _every_track(monkeypatch)
    src, out = source(spans), tmp_path / "clip.mp4"

    assert encode.export_clip_checked(src, probe(src), *CLIP, out, FMT, False, None, fade) is None

    got = probe(out)
    assert got.vduration == pytest.approx(3.0, abs=0.001)
    last = min(CLIP[1], max(end for _, end in spans)) - CLIP[0]
    assert got.audio_duration == pytest.approx(last, abs=0.025)  # an AAC frame
    _check(decode_pcm(out, sr=SR), spans, *CLIP, fade=fade, level=CLIP_LEVEL)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv", "ts"])
@pytest.mark.parametrize("name", ["long, short, long", "ever shorter", "ever longer"])
def test_other_containers_hold_every_track(source, tmp_path, monkeypatch, name, ext):
    _every_track(monkeypatch)
    spans = SPANS[name]
    src, wav, out = source(spans, ext), tmp_path / "audio16k.wav", tmp_path / "clip.mp4"
    info = probe(src)

    ffmpeg_utils.extract_audio(src, wav, info, tracks=range(len(spans)))
    encode.export_clip_checked(src, info, *CLIP, out, FMT, False, None, 0.1)

    # these containers put AAC a few ms off: only which tone sounds where, not its phase
    for path, start, end, level in ((wav, 0.0, LENGTH, LEVEL), (out, *CLIP, CLIP_LEVEL)):
        x = decode_pcm(path, sr=SR) / 32768
        for tone, (a, b) in zip(TONES, spans, strict=True):
            for t in np.arange(start + 1, end - 1, STEP):
                if min(abs(t - a), abs(t - b), abs(t + STEP - a), abs(t + STEP - b)) < 0.1:
                    continue
                seg = x[round((t - start) * SR) :][: round(STEP * SR)]
                turn = np.exp(-2j * np.pi * tone * np.arange(len(seg)) / SR)
                want = level if a <= t < b else 0.0
                got = 2 * abs(np.mean(seg * turn))
                assert got == pytest.approx(want, abs=0.2 * level), (path.name, tone, t)


@needs_ffmpeg
@pytest.mark.parametrize("name", ["second ends in the clip", "ever longer", "long, short, long"])
def test_a_clip_with_compressed_peaks_holds_every_track(source, tmp_path, monkeypatch, name):
    """The compressor and the limiter build on the same mix; a gain that changes nothing here."""
    _every_track(monkeypatch)
    spans, out = SPANS[name], tmp_path / "clip.mp4"
    peaks = encode.PeakPlan("light", -0.1, (0.0,)).filter(0)
    assert "acompressor" in peaks
    src = source(spans)

    encode.export_clip_checked(src, probe(src), *CLIP, out, FMT, False, None, 0.1, peaks)

    _check(decode_pcm(out, sr=SR), spans, *CLIP, fade=0.1, level=CLIP_LEVEL)


@needs_ffmpeg
@pytest.mark.parametrize(
    "name", ["second ends in the clip", "ever longer", "first starts after the second ended"]
)
def test_the_preview_and_the_waveform_hold_every_track(source, tmp_path, name):
    spans = SPANS[name]
    src, out = source(spans), tmp_path / "proxy.mp4"

    subprocess.run([find_tool("ffmpeg"), *proxy_args(src, out, len(spans))[1:]], check=True)
    _check(decode_pcm(out, sr=SR), spans)

    args = envelope.ffmpeg_args(str(src), len(spans))
    pcm = subprocess.run([find_tool("ffmpeg"), *args[1:]], capture_output=True, check=True).stdout
    peaks = envelope._fold(np.frombuffer(pcm, "<i2"))
    for t in np.arange(0, LENGTH, STEP):
        if any(abs(t + STEP / 2 - e) < STEP for span in spans for e in span if 0 < e < LENGTH):
            continue
        tracks = sum(a <= t < b for a, b in spans)
        loudest = peaks[round(t / envelope.BASE_S) :][: round(STEP / envelope.BASE_S)].max()
        assert loudest == pytest.approx(tracks * LEVEL, abs=0.2 * LEVEL), t


# --- memory -------------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["ends early", "starts late", "ends early, ts"])
def waiting(request, tmp_path_factory):
    """10 minutes whose first track has only the first or the last 5 s: the mix waits for it."""
    ext = "ts" if request.param.endswith("ts") else "mkv"
    out = tmp_path_factory.mktemp("waiting") / f"w.{ext}"
    late = ["-itsoffset", "595"] if request.param == "starts late" else []
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=600"]
    args += [*late, "-f", "lavfi", "-i", "sine=d=5:r=48000"]
    args += ["-f", "lavfi", "-i", "sine=d=600:r=48000"]
    args += ["-map", "0", "-map", "1", "-map", "2", "-c:v", "mpeg2video", "-g", "5"]
    subprocess.run([*args, "-c:a", "mp2", "-ac", "2", str(out)], check=True)
    return out


@needs_ffmpeg
@pytest.mark.slow
@pytest.mark.parametrize(
    "reader",
    [
        "analysis",
        "waveform",
        "preview",
        "clip",
        "short clip",
        "loudness",
        "window",
        "preview window",
    ],
)
def test_a_track_the_mix_waits_for_takes_no_memory(waiting, tmp_path, monkeypatch, reader):
    """#1939: the other track's sound was kept in memory until the file ended: 375 MB to 1.7 GB
    in these 10 minutes, several GB in a recording of hours."""
    if waiting.suffix == ".ts" and "clip" in reader:
        pytest.skip("a clip reads an MPEG-TS from one input")
    _every_track(monkeypatch)
    monkeypatch.setattr("cutpoint.audio_tracks.export_tracks", lambda *_a, **_k: (0, 1))
    info, out = probe(waiting), tmp_path / "out.mp4"
    calls: list[list[str]] = []
    with track_copy.keep_copies():
        _record(reader, waiting, info, out, calls, monkeypatch)
        args = [str(a).replace("error", "info") for a in calls[-1][1:]]  # after other reads
        done = subprocess.run(
            [find_tool("ffmpeg"), "-benchmark", *args], capture_output=True, check=True
        )

    peak = re.search(rb"maxrss=\s*(\d+)", done.stderr)
    assert peak is not None
    assert int(peak[1]) / 1024 < 130, "MB"


def _record(reader, waiting, info, out, calls, monkeypatch) -> None:
    """Append the ffmpeg command of ``reader`` to ``calls``; a copy of the tracks is made."""
    if reader == "analysis":
        monkeypatch.setattr(ffmpeg_utils, "run_progress", lambda args, *_: calls.append(args))
        monkeypatch.setattr(Path, "replace", lambda self, dst: dst)
        ffmpeg_utils.extract_audio(waiting, out.with_name("a.wav"), info, tracks=(0, 1))
    elif reader == "waveform":
        with tracks_apart(waiting, info, (0, 1)) as apart:
            calls.append(envelope.ffmpeg_args(str(waiting), 2, apart=apart))
    elif reader == "preview window":
        with tracks_apart(waiting, info, (0, 1), 100.0, 10.0, output_limit=True) as apart:
            calls.append(proxy_args(waiting, out, 2, lo=100.0, hi=110.0, apart=apart))
    elif reader == "preview":
        with tracks_apart(waiting, info, (0, 1)) as apart:
            calls.append(proxy_args(waiting, out, 2, apart=apart))
    elif "clip" in reader:
        monkeypatch.setattr(encode, "run", calls.append)
        cpu = ffmpeg_utils.VideoEncoder("cpu")
        span = (100.0, 110.0) if reader == "short clip" else (1.0, 599.0)
        encode._encode(cpu, waiting, info, *span, out, FMT, False, None, 0.1)
    elif reader == "window":
        real = ffmpeg_utils._exec

        def record(tool, args, *rest):
            if tool == "ffprobe":
                return real(tool, args, *rest)
            calls.append([tool, *args])
            return subprocess.CompletedProcess([], 0, b"", b"")

        monkeypatch.setattr(ffmpeg_utils, "_exec", record)
        ffmpeg_utils.read_pcm_window(waiting, info, 100.0, 110.0)
    else:
        monkeypatch.setattr(ffmpeg_utils, "run", lambda args: calls.append(args) or "")
        ffmpeg_utils.clip_momentary(waiting, 2, 1.0, 598.0)


@pytest.mark.parametrize(
    ("container", "starts", "ends", "span", "apart"),
    [
        (
            "mov,mp4,m4a",
            (0.0, 0.0),
            (3600.0, 3590.0),
            (0.0, None),
            (),
        ),  # no wait: one open, one index
        ("mov,mp4,m4a", (0.0, 0.0), (300.0, 3600.0), (0.0, None), (0, 0)),
        ("mov,mp4,m4a", (1800.5, 0.0), (3600.0, 3600.0), (0.0, None), (1792, 0)),
        ("mov,mp4,m4a", (1800.5, 0.0), (3600.0, 3600.0), (1700.0, 900.0), (96, 0)),
        ("mov,mp4,m4a", (1800.5, 0.0), (3600.0, 3600.0), (0.0, 900.0), (0, 0)),  # not in it
        (
            "matroska,webm",
            (0.0, 0.0),
            (3600.0, 3600.0),
            (0.0, None),
            (0, 0),
        ),  # may start late all the same
        ("matroska,webm", (0.0, 0.0), (300.0, 3600.0), (600.0, 15.0), (0, 0)),  # waits as long
        ("mpegts", (0.0, 0.0), (300.0, 3600.0), (0.0, None), ()),  # its clock needs every track
    ],
)
def test_tracks_are_read_apart_only_where_the_mix_may_wait_long(
    monkeypatch, container, starts, ends, span, apart
):
    monkeypatch.setattr(ffmpeg_utils, "track_starts", lambda info, _tracks: (info.astarts, True))
    info = media_info(
        duration=3600.0, audio_streams=2, container=container, astarts=starts, audio_ends=ends
    )
    assert mix_apart(info, (0, 1), *span) == apart


# --- what must not change -----------------------------------------------------------------------


@needs_ffmpeg
def test_tracks_of_equal_length_keep_their_samples(source):
    """Only the one silent sample at 48 kHz is new, which the resampling to 16 kHz can spread
    over the last milliseconds."""
    src = source(SPANS["equal"])
    clock = ffmpeg_utils.PCM_MIX_CLOCK
    before = (
        f"[0:a:0]{clock}[x];[0:a:1]{clock}[y];[x][y]amix=inputs=2:normalize=0:duration=longest[a]"
    )
    old, new = (
        np.frombuffer(
            subprocess.run(
                [find_tool("ffmpeg"), "-v", "error", "-i", str(src), "-filter_complex", graph,
                 "-map", "[a]", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                capture_output=True, check=True,
            ).stdout,
            "<i2",
        )
        for graph in (before, f"{ffmpeg_utils.clocked_mix((0, 1), clock=clock)}[a]")
    )  # fmt: skip
    assert abs(len(new) - len(old)) <= 1
    same = len(old) - SR // 100
    assert np.array_equal(old[:same], new[:same])


@needs_ffmpeg
def test_tracks_read_apart_keep_their_samples(tmp_path, monkeypatch):
    """#1939: 44.1 kHz, where ``adelay`` is inexact for most delays."""
    monkeypatch.setattr(ffmpeg_utils, "APART_MIN_S", 1.0)
    src = tmp_path / "late.mkv"
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=75", "-itsoffset", "67.137"]
    args += ["-f", "lavfi", "-i", "sine=d=5:r=44100", "-f", "lavfi", "-i", "sine=d=30:r=44100"]
    args += ["-map", "0", "-map", "1", "-map", "2", "-c:v", "mpeg2video", "-c:a", "pcm_s16le"]
    subprocess.run([*args, str(src)], check=True)
    apart = mix_apart(probe(src), (0, 1))
    assert apart == (64, 0)

    one, each = (
        subprocess.run(
            [find_tool("ffmpeg"), "-v", "error", *ffmpeg_utils.mix_inputs(src, (0, 1), delays),
             *ffmpeg_utils._map_tracks((0, 1), delays), "-ar", "44100", "-f", "s16le", "-"],
            capture_output=True, check=True,
        ).stdout
        for delays in ((), apart)
    )  # fmt: skip

    assert len(one) > 70 * 44100 * 2
    assert one == each


def test_one_track_is_read_without_a_mix():
    assert ffmpeg_utils.mix_head((1,)) == "[0:a:1]"
    assert ffmpeg_utils._map_tracks((1,)) == ["-map", "0:a:1", "-af", ffmpeg_utils.AUDIO_CLOCK]


@needs_ffmpeg
def test_a_cut_off_recording_is_still_found_short(source, tmp_path):
    """The mix ends with the sound that could be read, not where the header says."""
    whole, src = tmp_path / "whole.mp4", tmp_path / "cut.mp4"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(source(SPANS["equal"], "mp4")),
         "-map", "0", "-c", "copy", "-movflags", "+faststart", str(whole)],
        check=True,
    )  # fmt: skip
    data = whole.read_bytes()
    src.write_bytes(data[: len(data) * 2 // 3])
    info, wav = probe(src), tmp_path / "audio16k.wav"

    res = ffmpeg_utils.extract_audio(src, wav, info, tracks=(0, 1))

    quiet = dataclasses.replace(res, stderr="")  # found by the length alone
    record = analyze.check_read(src, info, 0.0, wav, tmp_path, quiet, (0, 1))
    assert record is not None and record["missing_s"] > 1


# --- audio made before --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ends", "tracks", "offset", "cut"),
    [
        ((30.0, 15.0), None, 0.0, 15.0),
        ((30.0, 10.0, 30.0), None, 0.0, 20.0),
        ((20.0, 10.0, 30.0), None, 0.0, 10.0),
        ((15.0, 30.0), None, 0.0, 0.0),  # the first track ends first: never lost
        ((30.0, 30.0), None, 0.0, 0.0),
        ((30.0, 29.8), None, 0.0, 0.0),  # an estimated end
        ((30.0,), None, 0.0, 0.0),
        ((), None, 0.0, 0.0),
        ((30.0, 15.0, 30.0), (0, 2), 0.0, 0.0),  # the short one is not mixed
        ((30.0, 15.0), (1,), 0.0, 0.0),
        ((30.0, 15.0), None, 20.0, 10.0),  # a recovered part
        ((30.0, None), None, 0.0, 30.0),  # not known where it ends
        ((None, 30.0), None, 0.0, 0.0),
    ],
)
def test_mix_cut_is_what_the_first_track_has_after_another_ended(ends, tracks, offset, cut):
    info = media_info(duration=30.0, audio_streams=len(ends), audio_ends=ends)
    assert mix_cut(info, tracks, offset) == pytest.approx(cut)


@pytest.mark.parametrize("version", [None, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("ends", [(30.0, 15.0), (15.0, 30.0), (30.0, 30.0)])
def test_only_an_old_wav_that_may_lack_sound_is_made_again(tmp_path, ends, version):
    """Version 4 too: runs of the main branch marked cut WAVs with it."""
    cdir = tmp_path / "cdir"
    cdir.mkdir()
    wav = cdir / "audio16k.wav"
    with wave.open(str(wav), "wb") as w:
        w.setparams((1, 2, SR, 0, "NONE", ""))
        w.writeframes(bytes(30 * SR * 2))
    (cdir / "transcript-small.json").write_text("x", encoding="utf-8")
    if version is not None:
        cache.save_json(cdir / analyze.CLOCK_FILE, {"version": version})
    info = media_info(
        duration=30.0, audio_streams=2, audio_ends=ends, astarts=(0.0, 0.0), container="mov,mp4"
    )

    analyze._audio_clock(Path("a.mp4"), info, 0.0, cdir)

    if ends == (30.0, 15.0) and version != 5:
        assert list(cdir.iterdir()) == []
    else:
        assert wav.exists() and (cdir / "transcript-small.json").exists()
        assert cache.load_json(cdir / analyze.CLOCK_FILE) == {"version": analyze.CLOCK_VERSION}


def test_a_version_4_wav_is_not_read_for_late_starts_again(tmp_path, monkeypatch):
    def fail(*_a, **_k):
        raise AssertionError("the starts were judged by version 4")

    monkeypatch.setattr(analyze, "track_starts", fail)
    (tmp_path / "audio16k.wav").write_bytes(b"x")
    cache.save_json(tmp_path / analyze.CLOCK_FILE, {"version": 4})
    info = media_info(duration=30.0, audio_streams=2, audio_ends=(30.0, 30.0), astarts=(0.0, 0.0))

    analyze._audio_clock(Path("a.mkv"), info, 0.0, tmp_path)

    assert (tmp_path / "audio16k.wav").exists()


@pytest.mark.parametrize(("ends", "own"), [((30.0, 15.0), True), ((15.0, 30.0), False)])
def test_only_a_source_that_may_lack_sound_gets_a_new_preview_and_waveform(
    tmp_path, monkeypatch, ends, own
):
    src, project = tmp_path / "a.mkv", tmp_path / "project"
    src.write_bytes(b"x")
    info = media_info(duration=30.0, audio_streams=2, audio_ends=ends, astarts=(0.0, 0.0))
    patch_ui(monkeypatch, "probe", lambda _path: info)
    media = ui.Media()
    monkeypatch.setattr(media, "_write_envelope", lambda *_a: None)
    key = media.key(src)
    assert key is not None
    old = {"step": 0.05, "peaks": [0.5]}
    folder = project / ui.UI_DIR / "envelope"
    folder.mkdir(parents=True)
    cache.save_json(folder / f"{key}-{ui.ENVELOPE_VERSION}.json", old)

    assert media.envelope(project, str(src)) == ({"pending": True} if own else old)
    assert (media._proxy_key(key) != key) == own
    assert media._kept_keys(key) == {media._proxy_key(key)}
    media.shutdown()


# --- a track that starts after the part ffprobe reads -------------------------------------------
# ffprobe reports such a track to start with the file and, as its length, the container's

LATE_SPANS: dict[str, Spans] = {
    "late": ((0, 30), (12, 20)),
    "both late": ((12, 30), (12, 20)),  # no delay between them (#1878) gives the WAV away
    "late, the first not at 0": ((0.3, 30), (12, 20)),  # a delay already in the reported starts
    "late after the first": ((0, 10), (12, 20)),
    "first late": ((12, 20), (0, 30)),
    "equal": _ends(30, 30),
}


@pytest.fixture(scope="module")
def late_source(tmp_path_factory):
    """``late_source(name, ext)``: the 30 s file of ``LATE_SPANS[name]``, made once."""
    folder = tmp_path_factory.mktemp("late-ends")

    def get(name: str, ext: str) -> Path:
        out = folder / f"{name}.{ext}"
        return out if out.exists() else _make(out, LATE_SPANS[name], 30.0)

    return get


@pytest.fixture
def packet_reads(monkeypatch) -> list[str | None]:
    """The stream of each packet read, which still runs."""
    seen: list[str | None] = []
    real = ffmpeg_utils.ffprobe_json

    def spy(path, **kw):
        if "packet" in (kw.get("entries") or ""):
            seen.append(kw.get("streams"))
        return real(path, **kw)

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", spy)
    return seen


def _marked(cdir: Path, version: int) -> Path:
    """The folder of an earlier run whose WAV is marked ``version``; the WAV."""
    cdir.mkdir(exist_ok=True)
    (cdir / "audio16k.wav").write_bytes(b"x")
    cache.save_json(cdir / analyze.CLOCK_FILE, {"version": version})
    return cdir / "audio16k.wav"


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mkv", "ts"])
@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("name", ["late", "both late"])
def test_a_late_track_does_not_hide_the_lost_sound(
    late_source, tmp_path, packet_reads, name, ext, version
):
    src = late_source(name, ext)
    info = probe(src)
    wav = _marked(tmp_path / "cdir", version)

    analyze._audio_clock(src, info, 0.0, wav.parent)

    assert list(wav.parent.iterdir()) == []
    assert packet_reads == ([] if ext == "mkv" else ["a:0", "a:1"])
    packet_reads.clear()
    _marked(wav.parent, analyze.CLOCK_VERSION)  # the extract that follows
    analyze._audio_clock(src, info, 0.0, wav.parent)
    assert wav.exists() and packet_reads == []


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mkv", "ts"])
@pytest.mark.parametrize("name", ["late after the first", "first late", "equal"])
def test_a_version_4_wav_that_lacks_nothing_is_kept(late_source, tmp_path, packet_reads, name, ext):
    src = late_source(name, ext)
    wav = _marked(tmp_path / "cdir", 4)

    analyze._audio_clock(src, probe(src), 0.0, wav.parent)

    assert wav.exists()
    assert cache.load_json(wav.parent / analyze.CLOCK_FILE) == {"version": analyze.CLOCK_VERSION}
    if name == "equal":
        assert packet_reads == []


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mkv", "ts"])
@pytest.mark.parametrize("name", ["late", "late, the first not at 0", "equal"])
def test_the_waveform_and_the_preview_of_a_late_track(late_source, name, ext):
    src = late_source(name, ext)
    media = ui.Media()
    key = media.key(src)
    assert key is not None
    media.info(src, key)

    cut = name != "equal"
    assert (key in media.cut_mixes) == cut
    assert media._envelope_name(key, key in media.cut_mixes).endswith("-end.json") == cut
    # not the name of the previews made after #1724 and before #1917
    assert media._proxy_key(key) == media._tagged_key(key, apart=cut, cut=cut)
    media.shutdown()


@needs_ffmpeg
def test_an_mkv_track_ends_where_its_tag_says(late_source):
    info = probe(late_source("late", "mkv"))
    assert info.audio_ends == pytest.approx((30.0, 20.0), abs=0.1)
    assert analyze._audio_end(info, (1,)) == pytest.approx(20.0, abs=0.1)  # no read error


def test_an_mkv_track_without_a_tag_has_no_known_end(monkeypatch):
    audio = {"codec_type": "audio", "start_time": "0.0"}
    video = {"codec_type": "video", "width": 64, "height": 48, "avg_frame_rate": "25/1"}
    data = {
        "format": {"duration": "30.0", "start_time": "0.0", "format_name": "matroska,webm"},
        "streams": [
            video,
            audio | {"tags": {"DURATION": "00:00:30.000000000"}},
            audio | {"duration": "30.0"},  # the container's
        ],
    }
    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", lambda *_a, **_k: data)

    info = ffmpeg_utils._probe(Path("a.mkv"))

    assert info.audio_ends == (30.0, None)
    assert mix_cut(info) == 30.0
    assert analyze._audio_end(info, None) == 30.0  # as with the container's length


@pytest.mark.parametrize("stats", [True, False], ids=["mkvmerge", "ffmpeg"])
def test_the_tag_of_an_mkvmerge_track_that_starts_late_is_not_its_end(tmp_path, monkeypatch, stats):
    """Tracks at 12-30 s and 0-20 s: mkvmerge tags the first with its length, 18 s."""
    written = {"_STATISTICS_WRITING_APP-eng": "mkvmerge v80.0"} if stats else {}
    audio = {"codec_type": "audio", "start_time": "0.0"}
    video = {"codec_type": "video", "width": 64, "height": 48, "avg_frame_rate": "25/1"}
    first = {"DURATION": f"00:00:{18 if stats else 30}.000000000"} | written
    data = {
        "format": {"duration": "30.0", "start_time": "0.0", "format_name": "matroska,webm"},
        "streams": [
            video,
            audio | {"duration": "30.0", "tags": first},  # no packet seen: the container's
            audio | {"tags": {"DURATION": "00:00:20.000000000"} | written},
        ],
    }
    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", lambda *_a, **_k: data)

    info = ffmpeg_utils._probe(Path("a.mkv"))

    assert info.audio_ends == (None if stats else 30.0, 20.0)
    assert mix_cut(info) == 10.0
    assert analyze._audio_end(info, (0,)) == 30.0
    wav = _marked(tmp_path / "cdir", 4)
    analyze._audio_clock(Path("a.mkv"), info, 0.0, wav.parent)
    assert not wav.exists()
    _marked(wav.parent, analyze.CLOCK_VERSION)  # the extract that follows: made again only once
    analyze._audio_clock(Path("a.mkv"), info, 0.0, wav.parent)
    assert wav.exists()


def test_the_length_of_an_mkvmerge_track_counts_from_its_start(tmp_path):
    """Tracks at 4.5-24 s and 0-20 s, the late start seen: the first is tagged 19.5 s, its
    length, and an old mix lacks what it has from 20 s on."""
    info = media_info(
        duration=24.0, audio_streams=2, audio_ends=(19.5, 20.0), astarts=(4.5, 0.0),
        container="matroska,webm",
    )  # fmt: skip
    assert mix_cut(info) == pytest.approx(4.0)
    assert mix_cut(info, starts=info.astarts) == pytest.approx(4.0)
    assert mix_cut(dataclasses.replace(info, container="mov,mp4")) == 0.0  # an end there
    assert analyze._audio_end(info, (0,)) == 19.5  # no read error is made up
    wav = _marked(tmp_path / "cdir", 4)
    analyze._audio_clock(Path("a.mkv"), info, 0.0, wav.parent)
    assert not wav.exists()
    _marked(wav.parent, analyze.CLOCK_VERSION)  # the extract that follows: made again only once
    analyze._audio_clock(Path("a.mkv"), info, 0.0, wav.parent)
    assert wav.exists()


def test_an_unread_start_of_a_ts_track_is_tried_again(tmp_path, monkeypatch):
    """The WAV stays, unmarked, and a cleanup keeps the preview a good read would name."""
    info = media_info(
        duration=30.0, audio_streams=2, audio_ends=(29.9, 30.0), astarts=(0.0, 0.0),
        container="mpegts",
    )  # fmt: skip
    late = {"a:0": "0.0", "a:1": "12.0"}
    fail = True

    def packets(_path, *, streams, **_kw):
        if fail:
            raise FFmpegError("timed out")
        return {"packets": [{"pts_time": late[streams]}]}

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", packets)
    patch_ui(monkeypatch, "probe", lambda _path: info)
    wav = _marked(tmp_path / "cdir", 4)

    analyze._audio_clock(Path("a.ts"), info, 0.0, wav.parent)
    assert wav.exists()
    assert cache.load_json(wav.parent / analyze.CLOCK_FILE) == {"version": 4}
    unread = ui.Media()
    unread.info(tmp_path / "a.ts", "k")
    assert unread._proxy_key("k") == "k"

    fail = False
    analyze._audio_clock(Path("a.ts"), info, 0.0, wav.parent)
    assert not wav.exists()
    read = ui.Media()
    read.info(tmp_path / "a.ts", "k")
    assert read._proxy_key("k") in unread._kept_keys("k")
    for media in (unread, read):
        media.shutdown()
