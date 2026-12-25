"""Clips without any sound in their range get a silent track as long as the clip and the picture
they have with sound (#1955), a warning tells when the sound there could not be read, and a
damaged spot is noticed although that track has full length (#1952). ffmpeg 7 and later fail on
such a clip, 6.1 leaves the audio stream out: the tests run as the ffmpeg here does and with
:func:`_as_ffmpeg_7`. In an MPEG-TS/PS with several audio tracks, where it cannot be told whether
the range has sound, the silent clip gets a warning that says so (#2070).

There, a clip that leaves audio tracks out of the mix has picture and sound in the same place
as one that mixes them all, also when a left-out track starts first (#1968)."""

from __future__ import annotations

import itertools
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import media_info, needs_ffmpeg
from cutpoint import assemble, audio_tracks, encode, ffmpeg_utils, jsonout
from cutpoint import sound as sound_files
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import VideoEncoder, decode_pcm, find_tool, probe
from cutpoint.pano import project, render
from pano_helpers import x3clip

LENGTH = 12.0  # of every source (s)
CLIP = (5.0, 7.0)
SHIFTED = (4.7, 5.7)  # ffmpeg 6.1 finds no sound here in a later TS track read alone (#1955)
CUT = 8.0  # where the damaged sources stop (s)
FMT = encode.OutputFormat(64, 48, 25)
PEAKS = encode.PeakPlan("light", -0.1, (0.0,)).filter(0)
Spans = tuple[tuple[float, float], ...]  # (start, end) of each track (s)

EMPTY_AUDIO = (
    "ffmpeg failed (exit 234):\n"
    "[aost#0:1/aac @ 0x5581] Could not open encoder before EOF\n"
    "[aost#0:1/aac @ 0x5581] Task finished with error code: -22 (Invalid argument)\n"
    "[out#0/mp4 @ 0x5582] Nothing was written into output file, because at least one of its "
    "streams received no packets."
)


def _make(
    out: Path, spans: Spans, *extra: str, rate: str = "25", video: float = LENGTH, vf: str = "null"
) -> Path:
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"testsrc=size=64x48:rate={rate}:duration={video}"]
    for tone, (start, end) in zip((440, 1000), spans, strict=False):
        args += ["-itsoffset", str(start), "-f", "lavfi"]
        args += ["-i", f"sine=f={tone}:d={end - start}:sample_rate=48000"]
    args += [a for i in range(len(spans) + 1) for a in ("-map", str(i))]
    args += ["-vf", vf, "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast"]
    args += ["-g", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", *extra]
    subprocess.run([*args, str(out)], check=True)
    return out


def _cut_off(src: Path, at: float) -> Path:
    """``src`` ends in its data where the picture of ``at`` s starts, though its header says
    that it goes on."""
    packets = ffmpeg_utils.ffprobe_json(src, entries="packet=pts_time,pos", streams="v:0")
    pos = min(int(p["pos"]) for p in packets["packets"] if float(p["pts_time"]) >= at)
    out = src.with_stem(f"{src.stem}-cut")
    out.write_bytes(src.read_bytes()[:pos])
    return out


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """``source(ext, *spans)``: the generated file, made once; ``cut`` cuts it off at CUT."""
    folder = tmp_path_factory.mktemp("without-sound")
    made: dict[tuple, Path] = {}

    def get(ext: str, *spans: tuple[float, float], cut: bool = False) -> Path:
        key = (ext, spans)
        if key not in made:
            extra = {
                "mp4": ["-movflags", "+faststart"],
                "mpg": ["-c:v", "mpeg2video", "-c:a", "mp2"],
            }
            made[key] = _make(folder / f"{len(made)}.{ext}", spans, *extra.get(ext, []))
        if cut and (*key, "cut") not in made:
            made[*key, "cut"] = _cut_off(made[key], CUT)
        return made[(*key, "cut") if cut else key]

    return get


def _as_ffmpeg_7(args, real, **kw) -> str:
    """``real(args)``, failing as ffmpeg 7 and later do when the audio comes out empty."""
    text = real(args, **kw)
    if "framecrc" in args:
        empty = not re.search(r"(?m)^0,", text)
    else:
        streams = ffmpeg_utils.ffprobe_json(args[-1], show_streams=True)["streams"]
        empty = "[a]" in args and all(s["codec_type"] != "audio" for s in streams)
    if empty:
        raise FFmpegError(EMPTY_AUDIO)
    return text


@pytest.fixture(params=["this ffmpeg", "as ffmpeg 7"])
def as_7(request) -> bool:
    return request.param == "as ffmpeg 7"


@pytest.fixture
def runs(as_7, monkeypatch) -> list[list[str]]:
    """The export's ffmpeg runs, flat and 360 (without the check for sound)."""
    calls: list[list[str]] = []
    real = ffmpeg_utils.run

    def run(args, **kw):
        if "framecrc" not in args:
            calls.append(args)
        return _as_ffmpeg_7(args, real, **kw) if as_7 else real(args, **kw)

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(render, "gpu_pass_for", lambda _path: None)  # the CPU, whatever GPU
    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(render, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda _src, n, *_a, **_k: tuple(range(n)))
    return calls


def _export(src: Path, out: Path, clip=CLIP, fade: float = 0.0, peaks: str = "", sound=None):
    return encode.export_clip_checked(
        src, probe(src), *clip, out, FMT, False, None, fade, peaks, sound=sound
    )


def _check_stops(export, runs: list[list[str]]) -> None:
    """``export()`` raises the error of the normal run, the only one."""
    with pytest.raises(FFmpegError, match=encode._EMPTY_STREAM_RE.pattern):
        export()
    assert [encode.SILENCE in r for r in runs] == [False]


def _check_silent(out: Path, length: float) -> None:
    got = probe(out)
    assert got.audio_streams == 1
    assert got.vduration == pytest.approx(length, abs=0.041)
    assert got.audio_duration == pytest.approx(length, abs=0.025)
    assert np.abs(decode_pcm(out, sr=16000)).max() <= 1


# --- silence -----------------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ends", "ext", "fade", "peaks"),
    [
        ((4.0,), "mp4", 0.0, ""),
        ((4.0,), "mp4", 0.1, ""),
        ((4.0, 3.0), "mp4", 0.1, PEAKS),
        ((4.0,), "mkv", 0.1, PEAKS),
        ((4.0, 3.0), "mkv", 0.0, ""),
        ((4.0,), "ts", 0.0, ""),
        ((4.0,), "ts", 0.1, PEAKS),
    ],
)
def test_a_clip_after_the_sound_is_silent(source, tmp_path, runs, ends, ext, fade, peaks):
    out = tmp_path / "clip.mp4"
    assert _export(source(ext, *((0.0, e) for e in ends)), out, CLIP, fade, peaks) is None
    _check_silent(out, 2.0)
    assert len(runs) == 2


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_clip_after_the_sound_of_several_ts_tracks(source, tmp_path, runs, unconfirmed, ext):
    """Silent with a warning on every version, as it cannot be told that there is no sound."""
    src, out = source(ext, (0.0, 4.0), (0.0, 3.0)), tmp_path / "clip.mp4"
    got = unconfirmed(lambda: _export(src, out, CLIP, 0.1, PEAKS))
    assert got == [_unconfirmed_warning("clip.mp4", src)]
    _check_silent(out, 2.0)
    assert [any(encode.SILENCE in a for a in r) for r in runs] == [False, True]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "spans", "clip"),
    [
        ("ts", ((6.5, 8.0), (6.5, 8.0)), (1.0, 3.0)),
        ("mpg", ((6.5, 8.0), (6.5, 8.0)), (1.0, 3.0)),
        ("ts", ((0.0, 3.0), (8.0, LENGTH)), (4.5, 6.5)),
    ],
    ids=["ts", "mpg", "gap-ts"],
)
def test_a_clip_before_the_sound_of_several_ts_tracks(
    source, tmp_path, runs, unconfirmed, ext, spans, clip
):
    """As after it, also where ffmpeg writes the clip without its sound (#2057)."""
    src, out = source(ext, *spans), tmp_path / "clip.mp4"
    assert unconfirmed(lambda: _export(src, out, clip)) == [_unconfirmed_warning("clip.mp4", src)]
    _check_silent(out, clip[1] - clip[0])
    assert [any(encode.SILENCE in a for a in r) for r in runs] == [False, True]


@needs_ffmpeg
def test_clips_of_several_ts_tracks_are_warned_about_each(source, tmp_path, runs, unconfirmed):
    """One warning per silent clip; none for a clip with sound of the same recording."""
    src = source("ts", (0.0, 4.0), (0.0, 3.0))

    def export() -> None:
        for name, clip in (("a.mp4", (1.0, 3.0)), ("b.mp4", CLIP), ("c.mp4", (8.0, 9.0))):
            assert _export(src, tmp_path / name, clip) is None

    got = unconfirmed(export)
    assert got == [_unconfirmed_warning(n, src) for n in ("b.mp4", "c.mp4")]
    assert np.abs(decode_pcm(tmp_path / "a.mp4", sr=16000)).max() > 1000


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "clip"),
    [("mp4", (1.0, 1.4)), ("mkv", (10.0, 12.0)), ("ts", (1.0, 3.0)), ("ts", (10.0, 12.0))],
)
def test_a_clip_before_the_sound_a_short_one_and_one_at_the_end(source, tmp_path, runs, ext, clip):
    out = tmp_path / "clip.mp4"
    assert _export(source(ext, (6.5, 8.0)), out, clip) is None
    _check_silent(out, clip[1] - clip[0])


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_a_clip_in_a_gap_of_the_sound_is_silent(tmp_path, runs, ext):
    parts = "between(t,0,3)+between(t,9,12)"
    src = _make(tmp_path / f"gap.{ext}", ((0.0, LENGTH),), "-af", f"aselect='{parts}'")
    out = tmp_path / "clip.mp4"
    assert _export(src, out) is None
    _check_silent(out, 2.0)


@needs_ffmpeg
def test_a_clip_with_sound_is_exported_once_as_before(source, tmp_path, runs):
    """Also one that holds only a little of it, whose audio keeps its own end."""
    for clip, length in (((1.0, 3.0), 2.0), ((3.5, 5.5), 0.5)):
        runs.clear()
        out = tmp_path / "clip.mp4"
        assert _export(source("mp4", (0.0, 4.0)), out, clip) is None
        assert len(runs) == 1
        assert encode.SILENCE not in runs[0]
        assert probe(out).audio_duration == pytest.approx(length, abs=0.05)
        assert np.abs(decode_pcm(out, sr=16000)).max() > 1000


@needs_ffmpeg
@pytest.mark.parametrize("how", ["copy", "encode", "crossfade"])
def test_a_silent_clip_joins_with_others(source, tmp_path, runs, how):
    src = source("mp4", (0.0, 4.0))
    files = [tmp_path / f"{i}.mp4" for i in range(3)]
    for out, clip in zip(files, [(0.5, 2.5), CLIP, (1.0, 3.0)], strict=True):
        _export(src, out, clip, 0.1)
    infos, final = [probe(f) for f in files], tmp_path / "final.mp4"

    if how == "copy":
        assemble.concat_copy(files, final, infos)
    elif how == "encode":
        assemble.concat_reencode(files, infos, final)
    else:
        assemble.crossfade(files, infos, final, 0.2)

    length = 6.0 - (0.4 if how == "crossfade" else 0.0)
    got = probe(final)
    assert got.vduration == pytest.approx(length, abs=0.05)
    assert got.audio_duration == pytest.approx(length, abs=0.05)
    pcm = np.abs(decode_pcm(final, sr=16000))
    for t, sound in ((1.0, True), (length / 2, False), (length - 1.0, True)):
        assert (pcm[round((t - 0.25) * 16000) : round((t + 0.25) * 16000)].max() > 1000) == sound


@needs_ffmpeg
def test_the_loudness_of_a_span_without_sound_has_no_blocks(source):
    assert ffmpeg_utils.clip_momentary(source("mp4", (0.0, 4.0)), 1, 5.0, 2.0) == []


# --- the picture of a silent clip --------------------------------------------------------------


def _gray(path: Path, *pre: str) -> np.ndarray:
    args = [find_tool("ffmpeg"), "-v", "error", *pre, "-i", str(path), "-map", "0:V:0"]
    args += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    data = subprocess.run(args, check=True, capture_output=True).stdout
    return np.frombuffer(data, np.uint8).reshape(-1, 48, 64).astype(np.int16)


def _check_picture(
    src: Path, out: Path, start: float, count: int = 49, slack: float = 0.1, *read: str
) -> None:
    """Each frame of ``out``, at least ``count``, is the one ``src`` shows then, give or take the
    rounding to frames (``slack``, s). ``read``: options for reading ``src``."""
    frames, got = _gray(src, *read), _gray(out)
    times = probe(src).vstart + np.arange(len(frames)) / FMT.fps
    assert len(got) >= count
    off = []
    for n, frame in enumerate(got):
        near = np.abs(frames - frame).mean(axis=(1, 2)).argmin()
        off.append(times[near] - start - n / FMT.fps)
    assert np.abs(off).max() < slack, np.round(off, 2)


def _moving(out: Path, audio: float, video: float, sound: float, *extra: str) -> Path:
    """A recording of bars that move all the time, every frame a keyframe (a read of an MPEG-TS may
    start at the one after the seek); ``audio`` and ``video`` (s) are their starts, ``sound`` the
    length of the audio."""
    args = [find_tool("ffmpeg"), "-v", "error", "-y", "-itsoffset", str(video)]
    args += ["-f", "lavfi", "-i", f"color=black:s=64x48:r=25:d={LENGTH}"]
    args += ["-itsoffset", str(audio), "-f", "lavfi", "-i", f"sine=d={sound}:sample_rate=48000"]
    bars = "lum='if(lt(X,mod(N,64)),220,30)*lt(Y,24)+if(lt(X,mod(N/8,64)),220,30)*gte(Y,24)'"
    args += ["-map", "0", "-map", "1", "-vf", f"geq={bars}:cb=128:cr=128", "-g", "1"]
    args += ["-pix_fmt", "yuv420p", "-b:v", "1M"]
    codecs = ("mpeg2video", "mp2") if out.suffix == ".mpg" else ("libx264", "aac")
    args += ["-c:v", codecs[0], "-c:a", codecs[1], *extra, str(out)]
    subprocess.run(args, check=True)
    return out


@needs_ffmpeg
@pytest.mark.parametrize(("audio", "video"), [(0.0, 0.5), (0.7, 0.0)], ids=["before", "after"])
@pytest.mark.parametrize("ext", ["ts", "wrapped.ts", "mpg", "mp4", "mkv"])
def test_a_silent_clip_shows_the_frames_of_its_range(tmp_path, runs, ext, audio, video):
    """In an MPEG-TS/PS also when the audio, which the silent run does not use, starts first; the
    33 bits of the wrapped clock end 4 s into the file."""
    extra = ("-output_ts_offset", f"{2**33 / 90000 - 4:.3f}") if ext == "wrapped.ts" else ()
    src = _moving(tmp_path / f"src.{ext}", audio, video, 3.0, *extra)
    for start in (5.6, 8.0):
        out = tmp_path / "clip.mp4"
        assert _export(src, out, (start, start + 2)) is None
        _check_silent(out, 2.0)
        _check_picture(src, out, start)


# --- sound that cannot be read -----------------------------------------------------------------


def _damage(
    src: Path, start: float = -1.0, end: float = 99.0, *, track: int = 0, zeros: bool = False
) -> Path:
    """``src`` with the packets of an audio ``track`` between ``start`` and ``end`` (s) damaged so
    that none can be decoded; ``zeros``: overwritten with zeros (as always in a TS)."""
    fstart = probe(src).fstart
    data = bytearray(src.read_bytes())
    entries = "packet=pos,size,pts_time"
    packets = ffmpeg_utils.ffprobe_json(src, entries=entries, streams=f"a:{track}")["packets"]
    picked = [p for p in packets if "pts_time" in p and "pos" in p]
    picked = [p for p in picked if start <= float(p["pts_time"]) - fstart < end]
    if src.suffix == ".ts":
        first = int(packets[0]["pos"])
        pid = data[first + 1] & 0x1F, data[first + 2]
        spots = [int(p["pos"]) for p in picked]
        for at in range(min(spots), len(data) if end > LENGTH else max(spots), 188):
            if (data[at + 1] & 0x1F, data[at + 2]) == pid:  # keeps the header with the time
                keep = 40 if data[at + 1] & 0x40 else 4
                data[at + keep : at + 188] = bytes(188 - keep)
    else:
        for p in picked:  # a frame with more bands than AAC has
            at, size = int(p["pos"]), int(p["size"])
            at += 4 if src.suffix == ".mkv" else 0  # the block's header
            data[at : at + size] = bytes(size) if zeros else b"\x01" + b"\xff" * (size - 1)
    out = src.with_stem(f"{src.stem}-damaged-{track}-{start:g}")
    out.write_bytes(data)
    return out


@pytest.fixture
def unread(caplog):
    """``unread(export)``: the clip warnings of ``export()``, the same in the log and --json."""

    def get(export) -> list[dict]:
        caplog.clear()
        with jsonout.run("clips") as res:
            export()
        found = [w for w in res.warnings if w["code"] == "sound_unreadable"]
        logged = [r.getMessage() for r in caplog.records if "could not be read" in r.getMessage()]
        assert logged == [w["message"] for w in found]
        return found

    return get


@pytest.fixture
def unconfirmed(caplog):
    """``unconfirmed(export)``: the ``sound_unconfirmed`` warnings of ``export()``, the same in
    the log and --json, and no other sound warning."""

    def get(export) -> list[dict]:
        caplog.clear()
        with jsonout.run("clips") as res:
            export()
        assert [w for w in res.warnings if w["code"] == "sound_unreadable"] == []
        found = [w for w in res.warnings if w["code"] == "sound_unconfirmed"]
        logged = [r.getMessage() for r in caplog.records if "cannot confirm" in r.getMessage()]
        assert logged == [w["message"] for w in found]
        return found

    return get


def _unconfirmed_warning(clip: str, src: Path) -> dict:
    message = (
        f"{clip} is silent: Cutpoint cannot confirm that {src.name} (MPEG-TS/PS with several "
        "audio tracks) has no sound in its range. Check the clip; if that part of the recording "
        "is quiet, nothing needs doing"
    )
    return {"code": "sound_unconfirmed", "message": message, "files": [str(src)]}


def _unread_warning(clip: str, src: Path) -> dict:
    message = f"{clip} is silent: its sound in {src.name} could not be read"
    return {"code": "sound_unreadable", "message": message, "files": [str(src)]}


@needs_ffmpeg
@pytest.mark.parametrize("where", [(), (4.0, 9.0)], ids=["everywhere", "in the clip"])
@pytest.mark.parametrize("ext", ["ts", "mp4", "mkv"])
def test_sound_that_cannot_be_read_is_silence_with_a_warning(tmp_path, runs, unread, ext, where):
    """ffmpeg knows no sample rate of the TS damaged everywhere."""
    src = _damage(_moving(tmp_path / f"src.{ext}", 0.0, 0.5, LENGTH), *where)
    out = tmp_path / "clip.mp4"
    sound = encode.ClipSound()
    got = unread(lambda: _export(src, out, (5.6, 7.6), sound=sound))
    assert got == [_unread_warning("clip.mp4", src)]
    assert sound.mark == "unreadable"  # the manifest's "sound" (#2079)
    _check_silent(out, 2.0)
    _check_picture(src, out, 5.6)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("codec", "ext"), [("ac3", "mp4"), ("eac3", "mov"), ("libmp3lame", "mkv"), ("mp2", "mkv")]
)
def test_unreadable_packets_without_a_frame_header_are_noticed(tmp_path, runs, unread, codec, ext):
    """ffprobe's parser drops them."""
    tool = [find_tool("ffmpeg"), "-v", "error", "-encoders"]
    if f" {codec} " not in subprocess.run(tool, capture_output=True, text=True, check=True).stdout:
        pytest.skip(f"ffmpeg without {codec}")
    src = _make(tmp_path / f"src.{ext}", ((0.0, LENGTH),), "-c:a", codec)
    src = _damage(src, 4.0, 9.0, zeros=True)
    out = tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out)) == [_unread_warning("clip.mp4", src)]
    _check_silent(out, 2.0)


@pytest.mark.parametrize("noparse", [True, False])
def test_packets_seen_with_or_without_the_parser_are_noticed(
    monkeypatch, tmp_path, unread, noparse
):
    """Only the parser tells the time of each frame in a packet of an MPEG-TS/PS."""

    def packets(*_a, options, **_k):
        found = [{"stream_index": 0, "pts_time": "6.0", "flags": "K__"}]
        streams = [{"index": 0, "codec_type": "audio"}]
        return {"streams": streams, "packets": found if ("+noparse" in options) == noparse else []}

    monkeypatch.setattr(encode, "ffprobe_json", packets)
    src = tmp_path / "src.ts"
    info = media_info(src, duration=LENGTH)
    got = unread(lambda: encode.warn_if_unread("clip.mp4", src, info, *CLIP, (0,)))
    assert got == [_unread_warning("clip.mp4", src)]


def _rates(src: Path) -> list[int]:
    """The sample rate ffprobe tells of each audio track of ``src`` (0: none)."""
    streams = ffmpeg_utils.ffprobe_json(src, entries="stream=sample_rate", streams="a")["streams"]
    return [int(s.get("sample_rate") or 0) for s in streams]


def _emptied(src: Path, track: int) -> Path:
    """The TS ``src`` without the packets of an audio ``track`` it still lists."""
    streams = ffmpeg_utils.ffprobe_json(src, entries="stream=id", streams="a")["streams"]
    pid, data = int(streams[track]["id"], 16), src.read_bytes()
    parts = [data[i : i + 188] for i in range(0, len(data), 188)]
    out = src.with_stem(f"{src.stem}-emptied-{track}")
    out.write_bytes(b"".join(p for p in parts if (p[1] & 0x1F) << 8 | p[2] != pid))
    return out


@needs_ffmpeg
@pytest.mark.parametrize("delay", [0.0, 0.02])
@pytest.mark.parametrize("track", [0, 1])
@pytest.mark.parametrize("broken", ["unreadable", "empty"])
def test_a_healthy_track_is_not_silenced_by_a_broken_one(
    source, tmp_path, runs, unread, track, broken, delay
):
    """ffmpeg 6.1 fails as on empty audio when it knows no sample rate of one of the tracks: the
    export stops or has the sound, and is never silent."""
    src = source("ts", (0.0, LENGTH), (delay, LENGTH))
    src = _damage(src, track=track) if broken == "unreadable" else _emptied(src, track)
    assert [bool(r) for r in _rates(src)] == [track == 1, track == 0]
    out = tmp_path / "clip.mp4"

    def export():
        try:
            _export(src, out, SHIFTED)
        except FFmpegError:
            return
        assert np.abs(decode_pcm(out, sr=16000)).max() > 1000

    assert unread(export) == []
    assert all(encode.SILENCE not in r for r in runs)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mp4", "mkv"])
def test_two_unreadable_tracks_are_silence_with_a_warning(source, tmp_path, runs, unread, ext):
    """Not in a TS: every ffmpeg fails there, and that stays."""
    src = _damage(_damage(source(ext, (0.0, LENGTH), (0.0, LENGTH))), track=1)
    out = tmp_path / "clip.mp4"
    if ext == "ts":
        _check_stops(lambda: _export(src, out), runs)
        return
    assert unread(lambda: _export(src, out)) == [_unread_warning("clip.mp4", src)]
    _check_silent(out, 2.0)


@needs_ffmpeg
@pytest.mark.parametrize("track", [0, 1])
@pytest.mark.parametrize("ext", ["ts", "mp4", "mkv"])
def test_an_unreadable_track_where_the_other_has_no_sound_is_warned_about(
    source, tmp_path, runs, unread, ext, track
):
    """Not in a TS: every ffmpeg fails there, and that stays."""
    spans = [(0.0, 4.0), (0.0, 4.0)]
    spans[track] = (0.0, LENGTH)
    src = _damage(source(ext, *spans), track=track)
    out = tmp_path / "clip.mp4"
    if ext == "ts":
        _check_stops(lambda: _export(src, out), runs)
        return
    assert unread(lambda: _export(src, out)) == [_unread_warning("clip.mp4", src)]
    _check_silent(out, 2.0)


@needs_ffmpeg
def test_a_clip_before_sound_that_starts_late_shows_the_frames_of_its_range(tmp_path, runs, unread):
    """ffprobe 6.1 knows no sample rate of such a track."""
    src = _moving(tmp_path / "src.ts", 8.0, 0.5, 4.0)
    out = tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out)) == []
    _check_silent(out, 2.0)
    _check_picture(src, out, CLIP[0])


@needs_ffmpeg
def test_a_clip_with_a_little_readable_sound_has_sound(source, monkeypatch):
    """Also where ffmpeg fails above its limit of decoding errors; 6.1 does only when nothing can
    be decoded, so the limit is applied here."""

    def run(args, **kw):
        text = ffmpeg_utils.run(args, **kw)
        if "-max_error_rate" not in args:
            raise FFmpegError("Decode error rate 0.98 exceeds maximum 0.666667")
        return text

    monkeypatch.setattr(encode, "run", run)
    src = _damage(_damage(source("mp4", (0.0, LENGTH)), -1.0, 6.7), 6.9)
    for end, sound in ((7.0, True), (6.5, False)):
        inputs = ["-ss", "5", "-t", str(end - 5), "-i", str(src)]
        assert encode.has_sound(inputs, f"[0:a:0]{encode.A_FMT}[a]", video=True) is sound


@needs_ffmpeg
def test_a_trimmed_clip_with_unreadable_sound_is_warned_about_once(source, tmp_path, runs, unread):
    src = _cut_off(_damage(source("mp4", (0.0, LENGTH))), CUT)
    out = tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out, (5.0, 10.0))) == [_unread_warning("clip.mp4", src)]
    assert probe(out).vduration < 3.2
    assert len(runs) > 2


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mp4", "mkv"])
def test_no_warning_where_the_recording_has_no_sound(source, tmp_path, runs, unread, ext):
    out = tmp_path / "clip.mp4"
    src = source(ext, (6.5, 8.0))
    for clip in ((1.0, 3.0), (4.4, 6.4), (8.2, 10.2), (10.0, 12.0)):
        sound = encode.ClipSound()
        assert unread(lambda clip=clip, sound=sound: _export(src, out, clip, sound=sound)) == []
        assert sound.mark is None
        _check_silent(out, 2.0)
    assert unread(lambda: _export(src, out, (6.0, 8.0))) == []
    assert unread(lambda: _export(source(ext), out)) == []


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_no_warning_in_a_gap_of_the_sound(tmp_path, runs, unread, ext):
    parts = "between(t,0,3)+between(t,9,12)"
    src = _make(tmp_path / f"gap.{ext}", ((0.0, LENGTH),), "-af", f"aselect='{parts}'")
    assert unread(lambda: _export(src, tmp_path / "clip.mp4")) == []


# --- a damaged spot ----------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("spans", [(), ((0.0, 4.0),)], ids=["no audio", "sound ended"])
def test_a_cut_off_recording_is_trimmed_and_reported(source, tmp_path, runs, spans, ext):
    out = tmp_path / "clip.mp4"
    rec = _export(source(ext, *spans, cut=True), out, (6.0, 10.0))

    assert rec is not None
    assert rec["failure_time"] == pytest.approx(CUT, abs=0.2)
    assert rec["retried"] is True
    assert rec["end"] == pytest.approx(rec["failure_time"] - encode.SAFE_END_MARGIN_S, abs=0.002)
    _check_silent(out, rec["end"] - 6.0)
    assert len(runs) == (6 if spans else 3)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("spans", [(), ((0.0, 4.0),)], ids=["no audio", "sound ended"])
@pytest.mark.parametrize("rate", ["1", "held"])
def test_low_and_variable_frame_rates_are_not_damage(tmp_path, runs, spans, ext, rate):
    vf = "select='not(between(t,5.5,8.5))'" if rate == "held" else "null"
    fps = "25" if rate == "held" else rate
    src = _make(tmp_path / f"src.{ext}", spans, rate=fps, vf=vf)
    for clip in ((4.5, 7.0), (9.5, 12.0)):
        assert _export(src, tmp_path / "clip.mp4", clip) is None


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv", "ts"])
def test_a_video_that_ends_before_the_audio_is_not_damage(tmp_path, runs, ext):
    parts = "between(t,0,3)+between(t,11,12)"
    src = _make(tmp_path / f"v.{ext}", ((0.0, LENGTH),), "-af", f"aselect='{parts}'", video=9.0)
    out = tmp_path / "clip.mp4"
    assert _export(src, out, (7.0, 10.0)) is None
    assert probe(out).audio_duration == pytest.approx(3.0, abs=0.025)


@pytest.mark.parametrize(
    ("fps", "last", "got", "complete"),
    [
        (25, 20.0, 5.0, True),
        (25, 20.0, 4.71, True),
        (25, 20.0, 4.6, False),
        (1, 20.0, 4.0, True),  # a frame of the source
        (1, 20.0, 3.0, False),
        (25, 13.0, 3.0, True),  # the video ends there
        (25, 13.0, 2.0, False),
    ],
)
def test_the_video_a_clip_can_have(fps, last, got, complete):
    info = media_info(duration=20.0, vduration=last, fps=Fraction(fps))
    assert encode.video_complete([info], 10.0, 15.0, got) is complete


@pytest.mark.parametrize(
    ("tags", "end"),
    [
        ({"DURATION": "00:00:09.500000000"}, 9.0),  # ffmpeg: the end on the file's clock
        ({"DURATION": "00:00:07.000000000", "_STATISTICS_TAGS": "DURATION"}, 8.0),  # a length
        ({}, 12.0),
    ],
)
def test_the_end_of_the_video_in_an_mkv(monkeypatch, tags, end):
    streams = [{"index": 0, "tags": {"DURATION": "00:00:11.000000000"}}, {"index": 1, "tags": tags}]
    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", lambda *_a, **_k: {"streams": streams})
    info = media_info(duration=12.0, container="matroska,webm", vindex=1, vstart=1.0, fstart=0.5)
    assert ffmpeg_utils.video_end(info) == pytest.approx(end)


# --- tracks left out of the mix ----------------------------------------------------------------

LOUD = 6.0  # where both tracks of :func:`_copied` turn from quiet to loud (s)


def _copied(
    out: Path,
    lead: float,
    first: tuple[float, float] = (0.0, LENGTH),
    *,
    keys: int = 1,
    picture: tuple[float, float] | None = None,
    second: tuple[float, float] | None = None,
    level: bool = False,
) -> Path:
    """The moving bars with the same sound on two audio tracks: the second one and the picture
    start ``lead`` (s) after the file, unless ``second`` and ``picture`` give their (start, end);
    the first one lasts for ``first``. A key frame every ``keys`` frames. ``level``: each half of a
    picture is one gray, the two another pair every frame, which a 360 view of the middle shows."""
    picture, second = picture or (lead, LENGTH), second or (lead, LENGTH)
    args = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi"]
    args += ["-i", f"color=black:s=64x48:r=25:d={LENGTH}", "-f", "lavfi", "-i"]
    # a rising tone: after a seek, ffmpeg can lose the MP2 frames of a steady one
    tone = f"(0.03+0.4*gte(t,{LOUD}))*sin(2*PI*(300*t+50*t*t))"
    args += [f"aevalsrc='{tone}':s=48000:d={LENGTH}"]
    bars = "lum='if(lt(X,mod(N,64)),220,30)*lt(Y,24)+if(lt(X,mod(N/8,64)),220,30)*gte(Y,24)'"
    bars = "lum='30+if(lt(Y,24),12*floor(N/16),12*mod(N,16))'" if level else bars
    graph = f"[0]geq={bars}:cb=128:cr=128,trim={picture[0]}:{picture[1]}[v];[1]asplit[x][y];"
    graph += f"[x]atrim={first[0]}:{first[1]}[a];[y]atrim={second[0]}:{second[1]}[b]"
    args += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-map", "[b]"]
    codecs = ("mpeg2video", "mp2") if out.suffix == ".mpg" else ("libx264", "aac")
    args += ["-c:v", codecs[0], "-c:a", codecs[1], "-pix_fmt", "yuv420p", "-b:v", "1M"]
    args += ["-g", str(keys), "-sc_threshold", "0" if codecs[0] == "libx264" else "1000000000"]
    subprocess.run([*args, str(out)], check=True)
    return out


@pytest.fixture(scope="module")
def copied(tmp_path_factory):
    """``copied(ext, lead)``: the file of :func:`_copied`, made once."""
    folder = tmp_path_factory.mktemp("copied")
    made: dict[tuple[str, float], Path] = {}

    def get(ext: str, lead: float) -> Path:
        if (ext, lead) not in made:
            made[ext, lead] = _copied(folder / f"{lead}.{ext}", lead)
        return made[ext, lead]

    return get


@pytest.fixture
def second_only(monkeypatch) -> None:
    """Only the second audio track is mixed; clips are made on the CPU."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(encode, "export_tracks", lambda *_a, **_k: (1,))
    monkeypatch.setattr(audio_tracks, "export_tracks", lambda *_a, **_k: (1,))


def _check_sound(pcm: np.ndarray, start: float, length: float) -> None:
    """16 kHz samples of ``length`` s from ``start`` have sound at once, loud from LOUD on."""
    level = np.abs(pcm.astype(np.int32))
    assert len(pcm) / 16000 == pytest.approx(length, abs=0.06)
    assert np.argmax(level > 300) / 16000 < 0.06
    assert start + np.argmax(level > 5000) / 16000 == pytest.approx(LOUD, abs=0.06)


def _check_clip(src: Path, out: Path, clip: tuple[float, float]) -> None:
    length = clip[1] - clip[0]
    # a seek in an MPEG-PS may land in a frame, so the next one is shown until then
    _check_picture(src, out, clip[0], round(length * FMT.fps) - 1, slack=0.2)
    assert probe(out).vduration == pytest.approx(length, abs=0.081)
    _check_sound(decode_pcm(out, sr=16000), clip[0], length)


@needs_ffmpeg
@pytest.mark.parametrize("clip", [(5.0, 8.0), (5.4, 6.2)], ids=["long", "short"])
@pytest.mark.parametrize("lead", [0.02, 0.5])
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_clip_is_in_place_when_a_left_out_track_starts_first(
    copied, second_only, tmp_path, unread, ext, lead, clip
):
    src, out = copied(ext, lead), tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out, clip)) == []
    _check_clip(src, out, clip)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_the_silent_export_has_the_same_picture(copied, second_only, tmp_path, ext):
    src, out = copied(ext, 0.5), tmp_path / "clip.mp4"
    encode._encode(
        VideoEncoder("cpu"), src, probe(src), *CLIP, out, FMT, False, None, 0.0, silent=True
    )
    _check_silent(out, 2.0)
    _check_picture(src, out, CLIP[0])


@needs_ffmpeg
@pytest.mark.parametrize("files", [False, True], ids=["recording", "sound files"])
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_the_loudness_is_measured_where_the_clip_is(copied, second_only, ext, files):
    """The ``--compress-peaks`` loudness of a clip, from the recording and from its sound files
    (#1978), where the clip is."""
    src = copied(ext, 0.5)
    if files:
        assert sound_files.ensure(src) is not None
        blocks = encode.file_momentary(src, probe(src), 5.0, 8.0, "c.mp4")
        assert blocks is not None
    else:
        blocks = ffmpeg_utils.clip_momentary(src, 2, 5.0, 3.0)
    assert len(blocks) == pytest.approx(30, abs=1)
    assert next(i for i, b in enumerate(blocks) if b > -25) == pytest.approx(10, abs=1)


def _undecodable(src: Path, track: int) -> Path:
    """The TS ``src`` with the AAC frames of an audio ``track`` from 4 s on damaged behind their
    headers, so ffmpeg finds each one and can decode none."""
    streams = ffmpeg_utils.ffprobe_json(src, entries="stream=id", streams="a")["streams"]
    pid, data = int(streams[track]["id"], 16), bytearray(src.read_bytes())
    spots: list[int] = []  # where each byte of the track is in the file
    for at in range(0, len(data), 188):
        if (data[at + 1] & 0x1F) << 8 | data[at + 2] != pid:
            continue
        first = at + 4 + (1 + data[at + 4] if data[at + 3] & 0x20 else 0)
        if data[at + 1] & 0x40:  # the header of a PES packet
            first += 9 + data[first + 8]
        spots += range(first, at + 188)
    frame = pos = 0
    while pos + 7 <= len(spots):
        head = [data[i] for i in spots[pos : pos + 7]]
        assert head[0] == 0xFF
        size = (head[3] & 3) << 11 | head[4] << 3 | head[5] >> 5
        if frame * 1024 / 48000 >= 4.0:
            for n, i in enumerate(spots[pos + 7 : pos + size]):
                data[i] = 0xFF if n else 0x01
        pos, frame = pos + size, frame + 1
    out = src.with_stem(f"{src.stem}-undecodable-{track}")
    out.write_bytes(data)
    return out


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "broken"),
    [
        ("ts", "undecodable"),
        ("ts", "damaged"),
        ("ts", "ended"),
        ("ts", "late"),
        ("ts", "empty"),
        ("mpg", "damaged"),
        ("mpg", "ended"),
        ("mpg", "late"),
    ],
)
def test_a_broken_left_out_track_stops_nothing(copied, monkeypatch, tmp_path, unread, ext, broken):
    """Nor does it move the clip. An MPEG-PS lists no track without packets."""
    kept = 0 if (ext, broken) == ("mpg", "late") else 1  # listed in the order they start there
    if broken == "late":
        src = _copied(tmp_path / f"late.{ext}", 0.0, (8.0, LENGTH))
    elif broken == "ended":
        src = _copied(tmp_path / f"ended.{ext}", 0.02, (0.0, 4.0))
    elif broken == "damaged":
        src = _damage(copied(ext, 0.02), 4.0, zeros=True)
    else:
        src = (_undecodable if broken == "undecodable" else _emptied)(copied(ext, 0.02), 0)
    rates = _rates(src)
    assert bool(rates[1 - kept]) == (broken not in ("late", "empty"))
    calls: list[list[str]] = []

    def run(args, **kw):
        calls.append(args)
        return ffmpeg_utils.run(args, **kw)

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda *_a, **_k: (kept,))
    monkeypatch.setattr(audio_tracks, "export_tracks", lambda *_a, **_k: (kept,))
    out = tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out)) == []
    _check_clip(src, out, CLIP)
    assert len(calls) == 1
    assert len(ffmpeg_utils.clip_momentary(src, 2, 5.0, 2.0)) == pytest.approx(20, abs=1)


def _encode_silent(info: ffmpeg_utils.MediaInfo, out: Path, clip: tuple[float, float]) -> None:
    encode._encode(
        VideoEncoder("cpu"), info.path, info, *clip, out, FMT, False, None, 0.0, silent=True
    )


def _export_silent(src: Path, out: Path, clip: tuple[float, float]) -> None:
    _encode_silent(probe(src), out, clip)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_clip_between_two_key_frames_shows_its_pictures(tmp_path_factory, second_only, ext):
    """A seek in a TS lands behind the last key frame, so ffmpeg has to start well before it."""
    folder = tmp_path_factory.mktemp("keys")
    src, out = _copied(folder / f"src.{ext}", 0.5, keys=250), folder / "clip.mp4"
    for clip in ((3.0, 4.0), (8.0, 9.0), (9.0, 10.0)):
        count = round((clip[1] - clip[0]) * FMT.fps) - 1
        _export(src, out, clip)
        _check_picture(src, out, clip[0], count)
        assert np.abs(decode_pcm(out, sr=16000)).max() > 300
        _export_silent(src, out, clip)
        _check_picture(src, out, clip[0], count)
        _check_silent(out, clip[1] - clip[0])


@needs_ffmpeg
@pytest.mark.parametrize("picture", [(4.0, LENGTH), (0.5, 4.0)], ids=["later", "ended"])
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_clip_without_a_picture_of_its_own_is_exported(tmp_path, second_only, ext, picture):
    """It shows the first picture after it, or the last one before it."""
    src, out = _copied(tmp_path / f"src.{ext}", 0.5, picture=picture), tmp_path / "clip.mp4"
    clip = (1.0, 2.0) if picture[0] == 4.0 else (4.5, 5.5)
    shown = _gray(src)[0 if picture[0] == 4.0 else -1]
    for export in (_export, _export_silent):
        export(src, out, clip)
        assert all(np.abs(frame - shown).mean() < 8 for frame in _gray(out))
        assert probe(out).duration == pytest.approx(1.0, abs=0.081)


@needs_ffmpeg
@pytest.mark.parametrize("clip", [(1.0, 2.0), (8.5, 9.5)], ids=["before", "after"])
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_clip_outside_the_kept_sound_is_silent(tmp_path, runs, second_only, unread, ext, clip):
    """Also with an ffmpeg that fails on empty audio, as the clip's place does not depend on the
    tracks read."""
    src, out = _copied(tmp_path / f"src.{ext}", 0.5, second=(3.0, 8.0)), tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out, clip)) == []
    _check_silent(out, 1.0)
    _check_picture(src, out, clip[0], 24)
    assert [any(encode.SILENCE in a for a in r) for r in runs] == [False, True]
    assert ffmpeg_utils.clip_momentary(src, 2, clip[0], 1.0) == []


@needs_ffmpeg
@pytest.mark.parametrize("off", [36000.0, 2**33 / 90000 - 4], ids=["10 h", "wrapped"])
def test_a_clip_is_in_place_far_into_the_clock(copied, second_only, tmp_path, off):
    """A recording whose timestamps start high, or wrap around within it."""
    src, out = tmp_path / "far.ts", tmp_path / "clip.mp4"
    cmd = [find_tool("ffmpeg"), "-v", "error", "-i", str(copied("ts", 0.5)), "-map", "0"]
    cmd += ["-c", "copy", "-output_ts_offset", f"{off:.6f}", str(src)]
    subprocess.run(cmd, check=True)
    _export(src, out, (5.0, 8.0))
    _check_clip(src, out, (5.0, 8.0))


@needs_ffmpeg
@pytest.mark.parametrize("early", [True, False], ids=["early", "late"])
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_clip_is_in_place_however_ffmpeg_seeks(
    copied, second_only, monkeypatch, tmp_path, ext, early
):
    """Versions of ffmpeg seek off by the file's start time in such a file, or do not."""
    src, out = copied(ext, 0.5), tmp_path / "clip.mp4"
    off = -probe(src).fstart if early else probe(src).fstart

    def shifted(module):
        def run(args, **kw):
            args = list(args)
            at = args.index("-ss") + 1
            args[at] = f"{float(args[at]) + off:.3f}"
            return real(args, **kw)

        real = module.run
        monkeypatch.setattr(module, "run", run)

    shifted(encode)
    _export(src, out, (5.0, 8.0))
    _check_clip(src, out, (5.0, 8.0))
    out.unlink()
    encode._encode(
        VideoEncoder("cpu"), src, probe(src), *CLIP, out, FMT, False, None, 0.0, silent=True
    )
    _check_picture(src, out, CLIP[0], slack=0.2)
    shifted(ffmpeg_utils)
    blocks = ffmpeg_utils.clip_momentary(src, 2, 5.0, 3.0)
    assert len(blocks) == pytest.approx(30, abs=1)
    assert next(i for i, b in enumerate(blocks) if b > -25) == pytest.approx(10, abs=1)


@pytest.mark.parametrize("container", ["mpegts", "mpeg"])
def test_silence_is_no_input_of_its_own_beside_copyts(monkeypatch, tmp_path, container):
    """ffmpeg 9.0.2 may hang on both. A silent clip of an MPEG-TS/PS is read with -copyts."""
    calls: list[list[str]] = []
    info = media_info(tmp_path / "v", LENGTH, container=container, audio_streams=1)
    monkeypatch.setattr(encode, "run", lambda args, **_k: calls.append(args) or "")
    monkeypatch.setattr(encode, "export_tracks", lambda *_a, **_k: (0,))
    _encode_silent(info, Path("c.mp4"), CLIP)
    (args,) = calls
    assert "-copyts" in args
    assert "lavfi" not in args
    at = args.index("-filter_complex")
    assert args[at + 2 : at + 4] == [
        "-filter_complex",
        f"{encode.SILENCE}:d=2.000,{encode.A_FMT}[a]",
    ]


@pytest.mark.parametrize(
    ("container", "kept", "starts", "placed"),
    [
        ("mov,mp4,m4a,3gp,3g2,mj2", (1,), (0.0, 0.5), False),
        ("matroska,webm", (0, 2), (0.5, 0.0, 0.5), False),
        ("mpegts", (0,), (0.5,), False),
        ("mpeg", (0, 1), (0.5, 0.5), False),
        ("mpegts", (1,), (0.5, 0.0), False),
        ("mpegts", (1,), (0.0, 0.5), True),
        ("mpeg", (1, 2), (0.0, 0.02, 0.5), True),
    ],
)
def test_a_ts_export_and_a_read_without_a_first_track_are_by_the_files_timestamps(
    monkeypatch, tmp_path, container, kept, starts, placed
):
    """An export of an MPEG-TS/PS, which reads the picture, always (#2091); a read of its sound
    alone (``placed``) when a track left out of it starts first, which it does not read either:
    what ffmpeg writes is the clip alone, so it stops at its end and holds nothing of the rest
    of the source in memory. One run each, without ffprobe. Picture and sound never share a
    graph, with or without ``-copyts``: ffmpeg 9.0.2 may then never end, also for a clip without
    sound in its range (#2057)."""
    calls: list[list[str]] = []
    info = media_info(
        tmp_path / "v", LENGTH, container=container, audio_streams=len(starts),
        astarts=starts, vstart=0.5, fstart=1.4,
    )  # fmt: skip
    for module in (encode, ffmpeg_utils):
        monkeypatch.setattr(module, "run", lambda args, **_k: calls.append(args) or "")
        monkeypatch.setattr(module, "ffprobe_json", lambda *_a, **_k: pytest.fail("ffprobe ran"))
    for module in (encode, audio_tracks):
        monkeypatch.setattr(module, "export_tracks", lambda *_a, **_k: kept)
    monkeypatch.setattr(ffmpeg_utils, "probe", lambda _p: info)

    def export(silent: bool) -> None:
        enc = VideoEncoder("cpu")
        encode._encode(
            enc, info.path, info, *CLIP, Path("c.mp4"), FMT, False, None, 0, silent=silent
        )

    export(False)
    export(True)
    ffmpeg_utils.clip_momentary(info.path, len(starts), 5.0, 2.0)

    plain = ["-ss", "5.000", "-t", "2.000", "-i", str(info.path)]
    ts = container in ffmpeg_utils.TS_CONTAINERS
    for args, by_clock in zip(calls, (ts, ts, placed), strict=True):
        graph = args[args.index("-filter_complex") + 1]
        assert ("-copyts" in args) == ("PTS-(" in graph) == by_clock
        at = args.index("-i")
        assert (args[at - 4 : at + 2] == plain) != by_clock
        # ffmpeg 9.0.2 may hang with a lavfi input beside -copyts, and with picture and sound
        # in one graph (#2057)
        assert not ("-copyts" in args and "lavfi" in args)
        assert args.count("-filter_complex") == (1 if "-vn" in args else 2)
        if "-vn" not in args:
            at = args.index("-filter_complex")
            assert args[at + 1].endswith("[v]") and "[a]" not in args[at + 1]
            assert args[at + 3].endswith("[a]") and "[v]" not in args[at + 3]
    clip, silent, loudness = calls
    assert clip.count("-map") == 2
    assert loudness[-1] == "-"
    assert silent.count("-map") == 2
    assert "null" not in [*clip, *silent]
    if not ts:
        assert f"{ffmpeg_utils.mix_head(kept)}{encode.A_FMT}" in clip[clip.index("-map") - 1]
    if not placed:
        graph = f"{ffmpeg_utils.mix_head(kept)}ebur128=peak=none"
        assert loudness[loudness.index("-filter_complex") + 1] == graph


# --- failures and encoders ---------------------------------------------------------------------


def _fake(monkeypatch, tmp_path, results, *, sound: bool):
    """Export a clip with ``run`` giving ``results`` in order (an error text is raised, None is
    a clip); returns the (encoder, silent) of each export run as they come."""
    calls: list[tuple[str, bool]] = []
    queue = iter(results)

    def run(args, **_kw):
        if "framecrc" in args:
            if not sound:
                raise FFmpegError(EMPTY_AUDIO)
            return "0, 0, 0, 1024, 4096, 0x1\n"
        calls.append((args[args.index("-c:v") + 1], any(encode.SILENCE in a for a in args)))
        error = next(queue)
        if error:
            raise FFmpegError(error)
        Path(args[-1]).write_bytes(b"x")
        return ""

    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "probe", lambda p: media_info(Path(p), duration=2.0))
    monkeypatch.setattr(encode, "warn_if_log", lambda *_a: None)

    def export():
        info = media_info(tmp_path / "src.mp4")
        out = tmp_path / "clip.mp4"
        return encode.export_clip_checked(info.path, info, 0.0, 2.0, out, FMT, False)

    return export, calls


@pytest.fixture
def gpu(monkeypatch):
    """An NVENC found by "auto"."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "auto")
    monkeypatch.setattr(ffmpeg_utils, "video_encoder", lambda: VideoEncoder("nvenc"))
    monkeypatch.setattr(ffmpeg_utils, "_forget_probe", lambda _ident: None)
    ffmpeg_utils.forget_gpu_encode_failure()
    yield
    ffmpeg_utils.forget_gpu_encode_failure()


def test_silence_is_made_with_the_gpu_encoder_without_a_fallback(
    gpu, monkeypatch, tmp_path, caplog
):
    export, calls = _fake(monkeypatch, tmp_path, [EMPTY_AUDIO, None], sound=False)
    caplog.set_level("WARNING")
    assert export() is None
    assert calls == [("h264_nvenc", False), ("h264_nvenc", True)]
    assert caplog.records == []
    assert not ffmpeg_utils._gpu_off()


NVENC_FAILED = (
    "[h264_nvenc @ 0x1] No capable devices found\n"
    "[vost#0:0/h264_nvenc @ 0x2] Error while opening encoder\n" + EMPTY_AUDIO.split("\n", 1)[1]
)


def test_unreadable_sound_is_warned_about_once_when_the_gpu_encoder_fails(
    gpu, monkeypatch, tmp_path, unread
):
    results = [NVENC_FAILED, NVENC_FAILED, None]
    export, calls = _fake(monkeypatch, tmp_path, results, sound=False)
    packets = [{"stream_index": 1, "pts_time": "1.0", "flags": "K__"}]
    streams = [{"index": 0, "codec_type": "video"}, {"index": 1, "codec_type": "audio"}]
    monkeypatch.setattr(
        encode, "ffprobe_json", lambda *_a, **_k: {"streams": streams, "packets": packets}
    )
    assert unread(export) == [_unread_warning("clip.mp4", tmp_path / "src.mp4")]
    assert len(calls) == 3
    packets[0]["flags"] = "KD_"  # cut away by an edit list
    monkeypatch.setattr(encode, "run", lambda args, **_kw: _empty_then_silent(args))
    assert unread(export) == []


def _empty_then_silent(args) -> str:
    if encode.SILENCE not in args:
        raise FFmpegError(EMPTY_AUDIO)
    Path(args[-1]).write_bytes(b"x")
    return ""


def test_a_failed_gpu_encoder_never_silences_a_clip_with_sound(gpu, monkeypatch, tmp_path):
    """Its messages end as those of empty audio do."""
    export, calls = _fake(monkeypatch, tmp_path, [NVENC_FAILED, None], sound=True)
    assert export() is None
    assert calls == [("h264_nvenc", False), ("libx264", False)]


@needs_ffmpeg
def test_a_failed_gpu_encoder_keeps_sound_that_starts_late(gpu, monkeypatch, tmp_path, unread):
    """ffprobe 6.1 knows no sample rate of such a track in a TS."""
    real = ffmpeg_utils.run

    def run(args, **kw):
        if "h264_nvenc" in args:
            raise FFmpegError(NVENC_FAILED)
        return real(args, **kw)

    monkeypatch.setattr(encode, "run", run)
    src = _moving(tmp_path / "src.ts", 8.0, 0.0, 4.0)
    out = tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out, (9.0, 11.0))) == []
    assert np.abs(decode_pcm(out, sr=16000)).max() > 1000


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_failed_gpu_encoder_keeps_the_sound_of_the_second_track(
    gpu, monkeypatch, source, tmp_path, unread, ext
):
    """The first track starts 20 ms before it and has ended in the clip."""
    real, calls = ffmpeg_utils.run, []

    def run(args, **kw):
        calls.append(args)
        if "h264_nvenc" in args:
            raise FFmpegError(NVENC_FAILED)
        return real(args, **kw)

    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda _src, n, *_a, **_k: tuple(range(n)))
    src, out = source(ext, (0.0, 4.0), (0.02, LENGTH)), tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out, SHIFTED)) == []
    assert np.abs(decode_pcm(out, sr=16000)).max() > 1000
    assert ["h264_nvenc" in c for c in calls] == [True, False]


@needs_ffmpeg
def test_a_failed_gpu_encoder_keeps_a_clip_with_a_track_left_out(
    gpu, monkeypatch, copied, tmp_path, unread
):
    real, calls = ffmpeg_utils.run, []

    def run(args, **kw):
        if "framecrc" not in args:  # the check for sound
            calls.append("h264_nvenc" in args)
        if "h264_nvenc" in args:
            raise FFmpegError(NVENC_FAILED)
        return real(args, **kw)

    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda *_a, **_k: (1,))
    src, out = copied("ts", 0.02), tmp_path / "clip.mp4"
    assert unread(lambda: _export(src, out)) == []
    _check_clip(src, out, CLIP)
    assert calls == [True, False]


@pytest.mark.parametrize("container", ["mpegts", "mpeg"])
def test_sound_is_not_looked_for_in_several_ts_tracks(monkeypatch, tmp_path, container):
    monkeypatch.setattr(encode, "run", lambda *_a, **_k: pytest.fail("a process was started"))
    info = media_info(tmp_path / "src", container=container, audio_streams=2)
    assert encode._heard(info.path, info, *CLIP, 0.0, "") is True


@pytest.mark.parametrize(
    ("version", "tracks", "packets", "stops"),
    [
        ("9.0.2", 2, False, False),
        ("9.0.2", 2, True, True),
        ("9.0.2", 1, False, False),
        ("6.1.1", 2, False, False),
    ],
    ids=["9-several-tracks", "9-several-tracks-packets", "9-one-track", "6-several-tracks"],
)
def test_a_clip_written_without_its_sound_is_taken_as_failed_on_ffmpeg_7(
    monkeypatch, tmp_path, version, tracks, packets, stops
):
    """With picture and sound in graphs of their own, ffmpeg 9.0.2 writes a clip without sound in
    its range with no audio stream instead of failing (#2057). From 7 on that is taken as the
    failure: it stops where the sound is not looked for and its tracks have packets there, else
    the clip is exported with silence, unconfirmed where the sound is not looked for (#2070), on
    6.1 too."""
    calls: list[bool] = []

    def run(args, **_kw):
        if "-version" in args:
            return f"ffmpeg version {version} Copyright (c) 2000-2026 the FFmpeg developers"
        if "framecrc" in args:
            raise FFmpegError(EMPTY_AUDIO)
        calls.append(any(encode.SILENCE in a for a in args))
        return ""

    for module in (encode, ffmpeg_utils):
        monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda _s, n, *_a, **_k: tuple(range(n)))
    monkeypatch.setattr(encode, "warn_if_log", lambda *_a: None)
    monkeypatch.setattr(encode, "probe", lambda p: media_info(p, 2.0, audio_streams=calls[-1]))
    streams = [{"index": i, "codec_type": "audio" if i else "video"} for i in range(tracks + 1)]
    found = [{"stream_index": 2, "pts_time": "6.0", "flags": "K__"}] if packets else []
    monkeypatch.setattr(
        encode, "ffprobe_json", lambda *_a, **_k: {"streams": streams, "packets": found}
    )
    info = media_info(tmp_path / "src.ts", LENGTH, container="mpegts", audio_streams=tracks)
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    sound = encode.ClipSound()

    def export() -> str:
        out = tmp_path / "clip.mp4"
        return encode._export(
            info.path, info, *CLIP, out, FMT, False, None, 0.0, "clip.mp4", sound=sound
        )

    if stops:
        with pytest.raises(FFmpegError, match=encode._EMPTY_STREAM_RE.pattern):
            export()
    else:
        export()
    assert calls == ([False] if stops else [False, True])
    assert sound.unconfirmed is (tracks > 1 and not stops)


def _several_ts_tracks(monkeypatch, tmp_path, written: bool, packets):
    """A unit export of CLIP from a two-track TS on ffmpeg 9.0.2 that leaves the sound out
    (``written``: exit 0 without an audio stream, else a -22 failure), with ``packets`` as what
    ffprobe finds (an exception is raised); returns it and whether each run had silence."""
    calls: list[bool] = []

    def run(args, **_kw):
        if "-version" in args:
            return "ffmpeg version 9.0.2 Copyright (c) 2000-2026 the FFmpeg developers"
        if "framecrc" in args:
            raise FFmpegError(EMPTY_AUDIO)
        calls.append(any(encode.SILENCE in a for a in args))
        if not written and not calls[-1]:
            raise FFmpegError(EMPTY_AUDIO)
        return ""

    def ffprobe_json(*_a, **_k):
        if isinstance(packets, BaseException):
            raise packets
        streams = [{"index": i, "codec_type": "audio" if i else "video"} for i in range(3)]
        return {"streams": streams, "packets": packets}

    for module in (encode, ffmpeg_utils):
        monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda _s, n, *_a, **_k: tuple(range(n)))
    monkeypatch.setattr(encode, "warn_if_log", lambda *_a: None)
    monkeypatch.setattr(encode, "probe", lambda p: media_info(p, 2.0, audio_streams=calls[-1]))
    monkeypatch.setattr(encode, "ffprobe_json", ffprobe_json)
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    info = media_info(tmp_path / "src.ts", LENGTH, container="mpegts", audio_streams=2)
    sound = encode.ClipSound()

    def export() -> str:
        out = tmp_path / "clip.mp4"
        return encode._export(
            info.path, info, *CLIP, out, FMT, False, None, 0.0, "clip.mp4", sound=sound
        )

    return export, sound, calls


@pytest.mark.parametrize("written", [True, False], ids=["exit 0", "-22"])
@pytest.mark.parametrize(
    "packets",
    [
        [{"stream_index": 2, "pts_time": "6.0", "flags": "K__"}],
        [{"stream_index": 1, "pts_time": "4.99", "duration_time": "0.021333", "flags": "K__"}],
        [{"stream_index": 1, "pts_time": "6.99", "flags": "K__"}],
        [
            {"stream_index": 1, "pts_time": "4.9", "duration_time": "0.02", "flags": "K__"},
            {"stream_index": 1},
        ],
        [{"stream_index": 1, "flags": "K__"}],
        FFmpegError("ffprobe failed"),
        OSError("no such file"),
    ],
    ids=[
        "in the clip",
        "reaching into it",
        "at its end",
        "untimed",
        "never timed",
        "ffprobe",
        "os",
    ],
)
def test_sound_that_may_be_there_still_stops_the_export(monkeypatch, tmp_path, written, packets):
    """A packet whose samples may be in the clip, or a failed check, is evidence (#2070)."""
    export, sound, calls = _several_ts_tracks(monkeypatch, tmp_path, written, packets)
    with pytest.raises(FFmpegError, match=encode._EMPTY_STREAM_RE.pattern):
        export()
    assert calls == [False]
    assert not sound.unconfirmed


@pytest.mark.parametrize("written", [True, False], ids=["exit 0", "-22"])
@pytest.mark.parametrize(
    "packets",
    [
        [],
        [{"stream_index": 1, "pts_time": "4.97", "duration_time": "0.021333", "flags": "K__"}],
        [{"stream_index": 1, "pts_time": "7.05", "flags": "K__"}],
        [{"stream_index": 1, "pts_time": "6.0", "flags": "KD_"}],
    ],
    ids=["none", "ending before", "after", "cut away"],
)
def test_no_packet_in_the_clip_gives_silence(monkeypatch, tmp_path, written, packets):
    export, sound, calls = _several_ts_tracks(monkeypatch, tmp_path, written, packets)
    export()
    assert calls == [False, True]
    assert sound.silent and sound.unconfirmed


def test_a_failed_gpu_encoder_does_not_silence_sound_that_cannot_be_confirmed(
    gpu, monkeypatch, source, tmp_path, unconfirmed
):
    """The silent run fails on the GPU too: the CPU tries the sound again (#2070)."""
    real, calls = ffmpeg_utils.run, []

    def run(args, **kw):
        if "framecrc" not in args:
            calls.append((args[args.index("-c:v") + 1], encode.SILENCE in " ".join(args)))
        if "h264_nvenc" in args:
            raise FFmpegError(NVENC_FAILED)
        return real(args, **kw)

    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda _src, n, *_a, **_k: tuple(range(n)))
    monkeypatch.setattr(encode, "ffprobe_json", lambda *_a, **_k: {"streams": [], "packets": []})
    src, out = source("ts", (0.0, LENGTH), (0.0, LENGTH)), tmp_path / "clip.mp4"
    assert unconfirmed(lambda: _export(src, out)) == []
    assert calls == [("h264_nvenc", False), ("h264_nvenc", True), ("libx264", False)]
    assert np.abs(decode_pcm(out, sr=16000)).max() > 1000


def _cat(src: Path) -> Path:
    src.write_bytes(src.read_bytes() * 2)
    return src


_FULL = ((0.0, LENGTH), (0.0, LENGTH))
_MPG, _AC3 = ("-c:v", "mpeg2video", "-c:a", "mp2"), ("-c:v", "mpeg2video", "-c:a", "ac3")
_WRAP = ("-output_ts_offset", f"{2**33 / 90000 - 6}")
# both tracks have sound 0-2 s and 6-8 s, its last frames reach to about 2.03 s; _BIG: a PES of
# its sound holds about 0.36 s, the last one from 1.81 s on
_GAP = ("-af", "aselect='between(t,0,2)+between(t,6,8)'")
_BIG = ("-pes_payload_size", "30000")
_GAPS = {
    "ts": ("ts", _GAP),
    "mp2": ("mpg", (*_MPG, *_GAP)),
    "ac3": ("mpg", (*_AC3, *_GAP)),
    "ts large pes": ("ts", (*_GAP, *_BIG)),
    "ac3 ts large pes": ("ts", (*_GAP, "-c:a", "ac3", *_BIG)),
}
# clips that start 0.1, 0.3 and 0.9 s after the sound of _GAP ends, and 0.05 s before
_AFTER_GAP = [
    (name, *_GAPS[name], (at, 4.5), sound)
    for name in _GAPS
    for at, sound in ((2.1, False), (2.3, False), (2.9, False), (1.95, True))
]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "spans", "extra", "clip", "sound"),
    [
        ("mpg", _FULL, _MPG, (4.0, 4.6), True),
        ("mpg", _FULL, _AC3, (4.0, 4.8), True),
        ("ts", _FULL, (), (4.0, 4.35), True),
        ("ts", ((5.95, LENGTH),) * 2, (), (4.0, 6.0), True),
        ("ts", ((0.0, 4.05),) * 2, (), (4.0, 6.0), True),
        ("mpg", ((5.9, LENGTH),) * 2, _MPG, (4.0, 6.0), True),
        ("ts", _FULL, ("-output_ts_offset", "100"), (4.0, 4.35), True),
        ("ts", _FULL, ("-muxdelay", "3"), (4.0, 4.35), True),
        ("mpg", _FULL, (*_MPG, "-muxdelay", "3"), (4.0, 4.6), True),
        ("ts", _FULL, _WRAP, (5.8, 6.2), True),
        ("ts", _FULL, ("cat",), (4.0, 4.35), True),
        ("ts", _FULL, ("-pes_payload_size", "30000"), (4.0, 4.35), True),
        ("ts", _FULL, ("-c:a", "ac3", "-pes_payload_size", "30000"), (4.0, 4.35), True),
        ("ts", ((0.0, 4.0), (0.0, LENGTH)), (), (5.0, 7.0), True),
        ("ts", ((0.0, 4.0), (0.0, 3.0)), (), (5.0, 7.0), False),
        ("mpg", ((0.0, 4.0), (0.0, 3.0)), _MPG, (5.0, 7.0), False),
        ("ts", ((6.5, 8.0),) * 2, (), (1.0, 3.0), False),
        ("mpg", ((6.5, 8.0),) * 2, _MPG, (1.0, 3.0), False),
        ("ts", ((0.0, 3.0), (8.0, LENGTH)), (), (4.5, 6.5), False),
        ("ts", ((6.0, LENGTH),) * 2, (), (4.0, 5.7), False),
        ("ts", ((6.0, LENGTH),) * 2, (), (4.0, 5.9), False),
        ("ts", ((6.0, LENGTH),) * 2, (), (4.0, 6.05), True),
        ("ts", ((0.0, 4.0),) * 2, (), (4.1, 6.0), False),
        ("ts", ((0.0, 4.0),) * 2, (), (3.95, 6.0), True),
        ("mpg", ((6.0, LENGTH),) * 2, _MPG, (4.0, 5.7), False),
        ("mpg", ((6.0, LENGTH),) * 2, _MPG, (4.0, 6.05), True),
        ("mpg", ((0.0, 4.0),) * 2, _MPG, (4.3, 6.0), False),
        ("mpg", ((0.0, 4.0),) * 2, _MPG, (3.95, 6.0), True),
    ],
    ids=[
        "mp2 short", "ac3 short", "ts short", "ts sound at the end", "ts sound at the start",
        "mp2 sound at the end", "ts offset", "ts muxdelay", "mp2 muxdelay", "ts wrap", "ts twice",
        "ts large pes", "ac3 ts large pes", "ts one track ended", "ts ended", "mp2 ended",
        "ts before", "mp2 before", "ts gap", "ts 0.3 s before", "ts 0.1 s before",
        "ts 0.05 s into", "ts 0.1 s after", "ts 0.05 s before the end", "mp2 0.3 s before",
        "mp2 0.05 s into", "mp2 0.3 s after", "mp2 0.05 s before the end",
    ],
)  # fmt: skip
def test_a_clip_of_several_ts_tracks_is_quiet_only_without_packets(
    tmp_path, monkeypatch, ext, spans, extra, clip, sound
):
    """Packets that reach into the clip are found however the audio is muxed (#2070)."""
    monkeypatch.setattr(encode, "export_tracks", lambda _src, n, *_a, **_k: tuple(range(n)))
    opts = [a for a in extra if a != "cat"]
    src = _make(tmp_path / f"src.{ext}", spans, *opts)
    if "cat" in extra:
        _cat(src)
    info = probe(src)
    assert encode._unsure(src, info, *clip)
    assert encode._quiet_unconfirmed(src, info, *clip) is not sound


@needs_ffmpeg
@pytest.mark.parametrize(
    ("name", "ext", "extra", "clip", "sound"),
    [
        *_AFTER_GAP,
        ("ts", *_GAPS["ts"], (2.5, 4.0), False),
        ("ts", *_GAPS["ts"], (3.0, 5.0), False),
        ("mp2", *_GAPS["mp2"], (2.5, 4.0), False),
        ("ts", *_GAPS["ts"], (4.6, 5.9), False),
        ("ts", *_GAPS["ts"], (5.95, 7.0), True),
    ],
    ids=[
        *(f"{n} {c[0]:g}" for n, *_, c, _s in _AFTER_GAP),
        "ts 2.5-4", "ts 3-5", "mp2 2.5-4", "ts until 0.1 s before", "ts from 0.05 s before",
    ],
)  # fmt: skip
def test_a_clip_after_sound_that_ends_is_quiet_from_its_last_frame(
    tmp_path, monkeypatch, name, ext, extra, clip, sound
):
    """The last packet before a gap reaches as far as its samples go, also in a PES of many
    frames, whose last one holds the clip from 1.95 s on (#2070)."""
    monkeypatch.setattr(encode, "export_tracks", lambda _src, n, *_a, **_k: tuple(range(n)))
    src = _make(tmp_path / f"src.{ext}", _FULL, *extra)
    info = probe(src)
    assert encode._unsure(src, info, *clip)
    assert encode._quiet_unconfirmed(src, info, *clip) is not sound


@pytest.fixture(scope="module")
def gapped(tmp_path_factory):
    """``gapped(name)``: the file of ``_GAPS[name]``, made once."""
    folder = tmp_path_factory.mktemp("gapped")
    made: dict[str, Path] = {}

    def get(name: str) -> Path:
        if name not in made:
            ext, extra = _GAPS[name]
            made[name] = _make(folder / f"{len(made)}.{ext}", _FULL, *extra)
        return made[name]

    return get


@needs_ffmpeg
@pytest.mark.parametrize(
    ("name", "clip"), [("ts", (2.5, 4.0)), ("ts", (3.0, 5.0)), ("mp2", (2.5, 4.0))]
)
def test_a_clip_right_after_the_sound_of_several_ts_tracks_is_silent(
    gapped, tmp_path, runs, unconfirmed, name, clip
):
    """With a warning, on every version (#2070)."""
    src, out = gapped(name), tmp_path / "clip.mp4"
    assert unconfirmed(lambda: _export(src, out, clip)) == [_unconfirmed_warning("clip.mp4", src)]
    _check_silent(out, clip[1] - clip[0])
    assert [any(encode.SILENCE in a for a in r) for r in runs] == [False, True]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("name", "clip"), [*((n, (1.95, 4.5)) for n in _GAPS), ("ts", (5.95, 7.0))]
)
def test_a_failed_gpu_encoder_keeps_sound_that_ends_or_starts_in_the_clip(
    gapped, gpu, monkeypatch, tmp_path, unconfirmed, name, clip
):
    """Its sound lasts 0.05 s into the clip, or starts 0.05 s into it."""
    real, calls = ffmpeg_utils.run, []

    def run(args, **kw):
        if "framecrc" not in args:
            calls.append("h264_nvenc" in args)
        if "h264_nvenc" in args:
            raise FFmpegError(NVENC_FAILED)
        return real(args, **kw)

    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda _src, n, *_a, **_k: tuple(range(n)))
    src, out = gapped(name), tmp_path / "clip.mp4"
    assert unconfirmed(lambda: _export(src, out, clip)) == []
    assert np.abs(decode_pcm(out, sr=16000)).max() > 1000
    assert calls == [True, False]


@pytest.mark.parametrize(
    ("times", "frames", "stops"),
    [
        (("4.5", "7.5"), [], True),
        (("4.5", "7.5"), [("4.5", "0.02")], False),
        (("4.5", "7.5"), [("4.5", "0.02"), ("4.97", "0.021333")], False),
        (("4.5", "7.5"), [("4.5", "0.02"), ("4.99", "0.021333")], True),
        (("4.5", "7.5"), [("4.5", None)], True),
        (("4.5",), [], True),
        (("4.5",), [("4.5", "0.02"), ("4.97", "0.021333")], False),
    ],
    ids=[
        "no frame", "a frame", "frames to its start", "a frame into it", "a frame without length",
        "the last pes", "the last pes with frames to its start",
    ],
)  # fmt: skip
def test_the_frames_of_the_parser_tell_how_far_a_pes_reaches(
    monkeypatch, tmp_path, times, frames, stops
):
    """A PES read without the parser, at 4.5 s, reaches up to the next one at 7.5 s, by 1 s at
    most (that much when it is the last one, though it tells the duration of one frame), unless
    the parser finds frames that start in that span: then to the end of them."""
    export, sound, calls = _several_ts_tracks(monkeypatch, tmp_path, True, [])
    pes = [{"stream_index": 1, "pts_time": t, "duration_time": "0.02", "flags": "K__"}
           for t in times]  # fmt: skip
    parsed = [
        {"stream_index": 1, "pts_time": t, "flags": "K__"} | ({"duration_time": d} if d else {})
        for t, d in frames
    ]
    streams = [{"index": i, "codec_type": "audio" if i else "video"} for i in range(3)]

    def ffprobe_json(*_a, options, **_k):
        return {"streams": streams, "packets": pes if "+noparse" in options else parsed}

    monkeypatch.setattr(encode, "ffprobe_json", ffprobe_json)
    if stops:
        with pytest.raises(FFmpegError, match=encode._EMPTY_STREAM_RE.pattern):
            export()
    else:
        export()
    assert calls == ([False] if stops else [False, True])
    assert sound.unconfirmed is not stops


def test_a_failed_gpu_encoder_on_a_clip_without_sound(gpu, monkeypatch, tmp_path):
    results = [NVENC_FAILED, NVENC_FAILED, None]
    export, calls = _fake(monkeypatch, tmp_path, results, sound=False)
    assert export() is None
    assert calls == [("h264_nvenc", False), ("h264_nvenc", True), ("libx264", True)]


@pytest.mark.parametrize(
    ("error", "sound"),
    [("No space left on device", False), (f"Error reinitializing filters!\n{EMPTY_AUDIO}", True)],
)
def test_other_failures_stay_failures(monkeypatch, tmp_path, error, sound):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    export, calls = _fake(monkeypatch, tmp_path, [error], sound=sound)
    with pytest.raises(FFmpegError) as got:
        export()
    assert str(got.value) == error
    assert calls == [("libx264", False)]


# --- 360 ---------------------------------------------------------------------------------------


def _render(src: Path, out: Path, start: float, end: float, **kw) -> dict:
    clip = x3clip(lrv=str(src), fps=25.0, frames=300, duration=LENGTH)
    path = {"keys": [{"t": t, "yaw": 10.0, "pitch": 0.0, "fov": 90.0} for t in (0.0, LENGTH)]}
    return render.render_segment(
        clip, path, start, end, out, fmt=render.Format360(64, 48, 25),
        src=project.RenderSource("sdk", (str(src),), "equirect", True, False, "test"), **kw,
    )  # fmt: skip


@needs_ffmpeg
@pytest.mark.parametrize("ends", [(4.0,), (4.0, 3.0)], ids=["one track", "two tracks"])
@pytest.mark.parametrize(("fade", "peaks"), [(0.0, ""), (0.25, PEAKS)])
def test_a_360_clip_after_the_sound_is_silent(source, tmp_path, runs, ends, fade, peaks):
    out = tmp_path / "clip.mp4"
    src = source("mp4", *((0.0, end) for end in ends))
    rec = _render(src, out, *CLIP, audio_fade=fade, peaks=peaks)
    assert rec["read_error"] is None and rec["sound"] is None  # no warning: no manifest mark
    _check_silent(out, 2.0)
    assert len(runs) == 2
    video = [r[: r.index("-i") + 2] for r in runs]  # an input of its own: placed as with sound
    assert video[0] == video[1]


@needs_ffmpeg
@pytest.mark.parametrize("where", [(), (4.0, 9.0)], ids=["everywhere", "in the clip"])
def test_a_360_clip_with_unreadable_sound_is_silent_with_a_warning(
    source, tmp_path, runs, unread, where
):
    """The warned clip's manifest "sound" (``ClipSound.mark``) is "unreadable" (#2079)."""
    src, out = _damage(source("mp4", (0.0, LENGTH)), *where), tmp_path / "clip.mp4"
    recs: list[dict] = []
    assert unread(lambda: recs.append(_render(src, out, *CLIP))) == [
        _unread_warning("clip.mp4", src)
    ]
    assert recs[0]["sound"] == "unreadable"
    _check_silent(out, 2.0)


@needs_ffmpeg
@pytest.mark.parametrize("track", [0, 1])
def test_unreadable_sound_on_any_track_of_a_360_recording_is_warned_about(
    source, tmp_path, runs, unread, track
):
    spans = [(0.0, 4.0), (0.0, 4.0)]
    spans[track] = (0.0, LENGTH)
    src, out = _damage(source("mp4", *spans), track=track), tmp_path / "clip.mp4"
    assert unread(lambda: _render(src, out, *CLIP)) == [_unread_warning("clip.mp4", src)]
    _check_silent(out, 2.0)


@needs_ffmpeg
@pytest.mark.parametrize("track", [0, 1])
def test_a_damaged_track_beside_a_healthy_one_stops_a_360_export_as_a_flat_one(
    source, tmp_path, runs, unread, track
):
    src = _damage(source("mp4", (0.0, LENGTH), (0.0, LENGTH)), track=track)
    out = tmp_path / "clip.mp4"

    def stops():
        for export in (_export, lambda src, out: _render(src, out, *CLIP)):
            with pytest.raises(FFmpegError):
                export(src, out)

    assert unread(stops) == []
    assert [encode.SILENCE in r for r in runs] == [False, False]  # no clip with silence
    assert not out.exists()


@needs_ffmpeg
def test_no_360_warning_where_the_recording_has_no_sound(source, tmp_path, runs, unread):
    out = tmp_path / "clip.mp4"
    for spans in ((), ((0.0, 4.0),)):
        assert unread(lambda spans=spans: _render(source("mp4", *spans), out, *CLIP)) == []


@needs_ffmpeg
def test_a_360_clip_with_sound_is_rendered_once(source, tmp_path, runs):
    assert _render(source("mp4", (0.0, 4.0)), tmp_path / "c.mp4", 1.0, 3.0)["read_error"] is None
    assert len(runs) == 1


@needs_ffmpeg
@pytest.mark.parametrize("clip", [(5.0, 7.0), (1.0, 2.0)], ids=["with sound", "silent"])
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_360_clip_is_in_place_when_a_left_out_track_starts_first(
    tmp_path, runs, monkeypatch, unread, ext, clip
):
    """As a flat clip; picture and sound have graphs of their own, the silence no input."""
    src = _copied(tmp_path / f"src.{ext}", 0.5, second=(3.0, 8.0), level=True)
    out = tmp_path / "clip.mp4"
    monkeypatch.setattr(encode, "export_tracks", lambda *_a, **_k: (1,))
    assert unread(lambda: _render(src, out, *clip, audio_fade=0.0)) == []
    args = runs[-1]
    assert "-copyts" in args and "lavfi" not in args and args.count("-filter_complex") == 2
    # a 360 render reads a picture without a range as full range
    full = ["-color_range", "pc"] if probe(src).color_range is None else []
    _check_picture(src, out, clip[0], round((clip[1] - clip[0]) * FMT.fps), 0.1, *full)
    if clip[0] < 3.0:
        _check_silent(out, clip[1] - clip[0])
    else:
        _check_sound(decode_pcm(out, sr=16000), clip[0], clip[1] - clip[0])


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("spans", [(), ((0.0, 4.0),)], ids=["no audio", "sound ended"])
def test_a_cut_off_360_recording_is_reported_and_ends_with_its_video(
    source, tmp_path, runs, spans, ext
):
    out = tmp_path / "clip.mp4"
    rec = _render(source(ext, *spans, cut=True), out, 6.0, 10.0)["read_error"]
    assert rec["failure_time"] == pytest.approx(CUT, abs=0.2)
    _check_silent(out, rec["end"] - 6.0)


def test_empty_audio_is_not_a_failure_of_the_360_gpu_decoder(monkeypatch, tmp_path, caplog):
    decoder = ffmpeg_utils.HwDecoder("cuda", None)
    calls: list[tuple[bool, bool]] = []
    results = itertools.chain([EMPTY_AUDIO], itertools.repeat(None))

    def run(args, **_kw):
        calls.append(("-hwaccel" in args, any(encode.SILENCE in a for a in args)))
        if error := next(results):
            raise FFmpegError(error)
        Path(args[-1]).write_bytes(b"x")
        return ""

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(render, "gpu_pass_for", lambda _p: decoder)
    monkeypatch.setattr(encode, "has_sound", lambda *_a, **_k: False)
    monkeypatch.setattr(render, "run", run)
    monkeypatch.setattr(render, "probe", lambda p: media_info(Path(p), duration=2.0))
    caplog.set_level("WARNING")

    assert _render(tmp_path / "v.mp4", tmp_path / "c.mp4", *CLIP)["read_error"] is None
    assert calls == [(True, False), (True, True)]
    assert caplog.records == []
