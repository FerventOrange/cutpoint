"""A clip of a recording whose sound did not all decode takes it from the sound files too: the
sound that decodes on its place, silence where it is damaged, and a ``sound_damaged`` warning;
a clip whose sound has a gap of more than half a second gets a ``sound_gap`` warning (#1978,
step 4d; #1963, #1957).

The recordings are damaged here, far from what is asserted: the bytes of every audio packet of
a 2 s stretch are scrambled (``noise`` bitstream filter: no codec decodes them, whatever it
conceals of a slightly damaged packet) or those packets are dropped. How many packets fail and
what a decoder makes of them differs between versions; the warnings' times are asserted within
a band, a click after the damage to the sample against the undamaged recording's."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import media_info, needs_ffmpeg
from cutpoint import encode, jsonout, sound
from cutpoint.ffmpeg_utils import find_tool, probe

FMT = encode.OutputFormat(64, 48, 25)
RATE = 48000
CLICK_S = 12.0  # a click on the left channel, after the damaged stretch (8-10 s)
CLIP = (6.0, 14.0)


def _ffmpeg(*args: str) -> None:
    cmd = [find_tool("ffmpeg"), "-v", "error", "-y", *args]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)


def _recording(path: Path, tracks: int = 1) -> Path:
    """16 s of a test picture and ``tracks`` AAC stereo tracks: a quiet sine and a click."""
    click = round(CLICK_S * RATE)
    tone = f"0.1*sin(2*PI*440*t)+0.8*eq(n,{click})|0.1*sin(2*PI*440*t)"
    args = ["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=25:duration=16"]
    args += ["-f", "lavfi", "-i", f"aevalsrc='{tone}':s={RATE}:d=16"]
    args += ["-map", "0:v", *[a for _ in range(tracks) for a in ("-map", "1:a")]]
    _ffmpeg(*args, "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(path))
    return path


def _damaged(base: Path, path: Path, bsf: str, track: int | None = 0) -> Path:
    """``base`` with ``bsf`` on its audio track ``track`` (None: on each)."""
    which = "-bsf:a" if track is None else f"-bsf:a:{track}"
    _ffmpeg("-i", str(base), "-map", "0", "-c", "copy", which, bsf, str(path))
    return path


def _between(a: float, b: float) -> str:
    return f"between(pts*tb\\,{a}\\,{b})"


SCRAMBLED = f"noise=amount='if({_between(8, 10)}\\,2\\,0)'"  # every 2nd byte of 8-10 s
DROPPED = f"noise=drop='{_between(8, 10)}'"


def _export(src: Path, out: Path, clip=CLIP) -> tuple[encode.ClipSound, list[dict], np.ndarray]:
    said = encode.ClipSound()
    with jsonout.run("clips") as res:
        encode.export_clip_checked(src, probe(src), *clip, out, FMT, False, sound=said)
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(out), "-map", "0:a:0", "-f", "f32le"]
    raw = subprocess.run([*args, "-"], check=True, capture_output=True, timeout=120).stdout
    return said, res.warnings, np.frombuffer(raw, "<f4").reshape(-1, 2)[:, 0]


def _spots(message: str) -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a, b in re.findall(r"(\d+\.\d)-(\d+\.\d) s", message)]


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")


@pytest.mark.slow
@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mkv", "mp4"])
def test_a_clip_over_damaged_sound_has_the_rest_on_its_place_and_a_warning(tmp_path, ext):
    """The packets of 8-10 s do not decode: the files hold silence there and every sample after
    it on its place (PyAV's frames keep their packets' times, so this holds whatever a version
    decodes of them). ``usable`` still refuses them (the analysis reads with ffmpeg)."""
    base = _recording(tmp_path / f"base.{ext}")
    src = _damaged(base, tmp_path / f"damaged.{ext}", SCRAMBLED)
    assert sound.ensure(base) is not None and sound.ensure(src) is not None
    assert sound.usable(src) is None and sound.for_clips(src) is not None

    _, _, want = _export(base, tmp_path / "base-clip.mp4")
    said, warnings, got = _export(src, tmp_path / "clip.mp4")

    assert said.from_files and said.mark == "damaged"
    assert [w["code"] for w in warnings] == ["sound_damaged"]
    assert "audio track 1 at" in warnings[0]["message"]
    [(a, b)] = _spots(warnings[0]["message"])
    assert 1.5 <= a <= 2.5 and 3.5 <= b <= 4.5  # 8-10 s of the recording, in the clip
    assert len(got) == len(want)
    # MKV keeps its timestamps to the millisecond, so sound placed after the damage may sit up
    # to half a millisecond from the undamaged recording's (16 samples on ffmpeg 9, 0 on 6.1)
    near = 2 + (round(0.0005 * RATE) if ext == "mkv" else 0)
    assert int(np.argmax(np.abs(got))) == pytest.approx(int(np.argmax(np.abs(want))), abs=near)
    assert np.abs(got[round(2.8 * RATE) : round(3.2 * RATE)]).max() < 1e-4  # silence inside it
    # the peak plan measures it from the files too (None: from the recording); ebur128 may
    # print the blocks of the silent stretch as nan, which are not read: not counted here
    blocks = encode.file_momentary(src, probe(src), *CLIP, "clip.mp4")
    assert blocks is not None and len(blocks) > 40


@pytest.mark.slow
@needs_ffmpeg
def test_a_clip_away_from_the_damage_and_the_old_export_get_no_warning(tmp_path, monkeypatch):
    src = _damaged(_recording(tmp_path / "base.mkv"), tmp_path / "damaged.mkv", SCRAMBLED)
    assert sound.ensure(src) is not None

    said, warnings, _ = _export(src, tmp_path / "after.mp4", (11.0, 14.0))
    assert said.from_files and said.mark is None and warnings == []

    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    said, warnings, _ = _export(src, tmp_path / "old.mp4")
    assert not said.from_files and said.mark is None and warnings == []


@pytest.mark.slow
@needs_ffmpeg
def test_one_undecodable_track_does_not_stop_the_export(tmp_path):
    """#1963: of two tracks, none of the second decodes: the clip has the first one's sound and
    a warning naming the second."""
    base = _recording(tmp_path / "base.mkv", tracks=2)
    src = _damaged(base, tmp_path / "damaged.mkv", "noise=amount=2", track=1)
    files = sound.ensure(src)
    assert files is not None and files.tracks[1].flag == "undecodable"

    said, warnings, got = _export(src, tmp_path / "clip.mp4")

    assert said.mark == "damaged"
    assert [w["code"] for w in warnings] == ["sound_damaged"]
    assert "audio track 2 throughout" in warnings[0]["message"]
    assert np.abs(got).max() > 0.5  # the first track's click


@pytest.mark.slow
@needs_ffmpeg
@pytest.mark.parametrize(
    ("tracks", "track", "told"),
    [(1, 0, True), (2, None, True), (2, 1, False)],
    ids=["one track", "both tracks", "one of two, under the other's sound"],
)
def test_a_gap_in_the_sound_is_told_where_the_clip_is_silent(tmp_path, tracks, track, told):
    """#1957: the packets of 8-10 s are missing and the sound goes on after them: told when no
    track of the clip's mix sounds there."""
    base = _recording(tmp_path / "base.mkv", tracks=tracks)
    src = _damaged(base, tmp_path / "gap.mkv", DROPPED, track=track)
    assert sound.ensure(src) is not None

    said, warnings, _ = _export(src, tmp_path / "clip.mp4")

    assert said.mark is None  # its sound is the recording's: nothing was lost in the export
    assert [w["code"] for w in warnings] == (["sound_gap"] if told else [])
    if told:
        message = warnings[0]["message"]
        [(length, at)] = re.findall(r"has no sound for (\d+\.\d) s at (\d+\.\d) s", message)
        assert 1.5 <= float(length) <= 2.5 and 1.5 <= float(at) <= 2.5


@pytest.mark.slow
@needs_ffmpeg
@pytest.mark.parametrize(
    "bsf",
    [
        f"noise=drop='{_between(4, 4.3)}'",  # a dropout under half a second
        "noise=drop='gt(pts*tb\\,9)'",  # the track ends in the clip
        "noise=drop='lt(pts*tb\\,7)'",  # it starts in the clip
    ],
    ids=["short dropout", "ends early", "starts late"],
)
def test_no_warning_for_a_short_dropout_or_a_track_that_ends_or_starts(tmp_path, bsf):
    src = _damaged(_recording(tmp_path / "base.mkv"), tmp_path / "cut.mkv", bsf)
    assert sound.ensure(src) is not None

    said, warnings, _ = _export(src, tmp_path / "clip.mp4", (2.0, 14.0))

    assert said.from_files and said.mark is None and warnings == []


def _track(number: int = 0, **kw) -> sound.SoundTrack:
    fields = {"file": Path("track-0.wav"), "flag": None, "start_sample": 0, "samples": 960000}
    fields |= kw
    return sound.SoundTrack(number, 1, "aac", rate=RATE, channels=2, layout="stereo", **fields)


def test_errors_and_the_silence_written_for_them_are_one_damaged_stretch():
    errors = tuple((t, "Invalid data") for t in (8.0, 8.02, 8.9, 12.0))
    gaps = ((3.0, 0.3), (8.0, 1.0), (14.0, -0.03), (15.0, 0.4))
    found = sound.trouble(_track(errors=errors, error_count=4, gaps=gaps, gap_count=4))
    assert found.damaged == ((8.0, 9.0), (12.0, 12.0))
    assert found.gaps == ((3.0, 3.3), (15.0, 15.4))  # samples dropped are not missing sound
    gone = _track(file=None, flag="undecodable", samples=0, error_count=3)
    assert sound.trouble(gone).damaged == ((-np.inf, np.inf),)
    assert sound.trouble(_track(file=None, flag="undecodable", samples=0)).damaged == ()


@pytest.mark.parametrize(
    ("gaps", "warned"),
    [
        (((3.0, 0.3), (5.0, 0.3)), False),
        (((3.0, 0.51),), True),
        (((3.0, 0.49),), False),
        (((3.0, 0.3), (3.3, 0.3)), True),  # abutting: one stretch
        (((3.0, 0.3), (3.3002, 0.3)), False),  # 0.2 ms of sound between them
        (((1.0, 2.0),), True),
    ],
    ids=["two 0.3 s holes", "0.51 s", "0.49 s", "abutting", "sound between", "before the clip"],
)
def test_one_stretch_over_half_a_second_is_told(gaps, warned):
    """Each silent stretch is judged on its own: they are not summed."""
    files = sound.SoundFiles(Path(), 0.0, 20.0, (_track(gaps=gaps, gap_count=len(gaps)),))
    _, told = encode._troubles(sound.Clocked(files, 0.0), [0], 2.0, 10.0)
    assert bool(told) is warned
    assert all(0.0 <= a < b <= 8.0 and b - a > encode.GAP_WARN_S for a, b in told)


def test_timestamp_jitter_is_no_gap():
    """As a real recording's sidecar has it (23 s, single-track AAC): 57 gaps of 20-79 ms, 1.45 s
    in all, between 19 samples dropped, some 0.145 ms apart. None is a stretch of its own."""
    rng = np.random.default_rng(7)
    lengths = rng.uniform(0.020, 0.079, 57)
    lengths *= 1.45 / lengths.sum()
    entries, t = [], 0.5
    for k, length in enumerate(lengths):
        entries.append((t, float(length)))
        t += float(length)
        if k % 3 == 0:  # samples dropped right after the gap: the next sound came early
            t += 0.000145
            entries.append((t, -0.022))
        t += 0.000145 if k % 3 == 0 else 0.3  # at least a little sound before the next gap
    assert t < 23.0
    track = _track(gaps=tuple(entries), gap_count=len(entries))
    found = sound.trouble(track)
    assert len(found.gaps) == 57 and max(b - a for a, b in found.gaps) < 0.08
    files = sound.SoundFiles(Path(), 0.0, 23.0, (track,))
    assert encode._troubles(sound.Clocked(files, 0.0), [0], 0.0, 23.0) == ((), ())


def test_sound_decoded_between_errors_is_not_silence():
    """Errors 0.9 s apart are one damaged stretch for the warning, but only the silence written
    for them (the gaps after them) is silent: with a gap of the other track over it all, the clip
    has no stretch over half a second without sound."""
    errors = tuple((t, "Invalid data") for t in (4.0, 4.9, 5.8))
    damaged = _track(errors=errors, error_count=3, **_gaps((4.0, 0.03), (4.9, 0.03), (5.8, 0.03)))
    files = sound.SoundFiles(Path(), 0.0, 20.0, (damaged, _track(1, **_gaps((4.0, 2.0)))))
    found = encode._troubles(sound.Clocked(files, 0.0), [0, 1], 2.0, 10.0)
    assert found[0] == ((0, 2.0, pytest.approx(3.83)),)
    assert found[1] == ()


def _gaps(*gaps: tuple[float, float]) -> dict:
    return {"gaps": gaps, "gap_count": len(gaps)}


@pytest.mark.parametrize(
    ("second", "want"),
    [
        ({}, ()),  # it sounds under the first one's gap
        (_gaps((4.0, 2.0)), ((2.0, 4.0),)),  # both missing at 4-6 s of the recording
        (_gaps((5.7, 1.0)), ()),  # missing at once 5.7-6.0 s: 0.3 s
        ({"samples": 4 * RATE}, ((2.0, 4.0),)),  # it ended for good at 4 s
        ({"start_sample": 7 * RATE, "samples": 3 * RATE}, ((2.0, 4.0),)),  # it starts at 7 s
        ({"file": None, "flag": "empty", "samples": 0}, ((2.0, 4.0),)),  # it has no sound
    ],
    ids=["sounding", "gap at once", "gaps overlap 0.3 s", "ended", "not started", "no file"],
)
def test_a_gap_of_two_tracks_is_told_where_both_are_silent(second, want):
    """The first track has a gap at 4-6 s of the recording (2-4 s of the clip 2-10 s)."""
    first = _track(**_gaps((4.0, 2.0)))
    files = sound.SoundFiles(Path(), 0.0, 20.0, (first, _track(1, **second)))
    _, told = encode._troubles(sound.Clocked(files, 0.0), [0, 1], 2.0, 10.0)
    assert [pytest.approx(s) for s in told] == list(want)


def test_tracks_that_only_end_or_start_are_no_gap():
    ended = _track(samples=3 * RATE)
    late = _track(1, start_sample=8 * RATE, samples=2 * RATE)
    files = sound.SoundFiles(Path(), 0.0, 20.0, (ended, late))
    assert encode._troubles(sound.Clocked(files, 0.0), [0, 1], 2.0, 10.0) == ((), ())


FAILED = ((8.0, "Invalid data found when processing input"),)
CHANGED = ((4.0, f"{sound.CHANGED}48000 Hz mono"),)
FFMPEG = "; its sound is read with ffmpeg"


@pytest.mark.parametrize(
    ("track", "shift", "analysis", "clips"),
    [
        (
            {"errors": FAILED, "error_count": 1},
            0.0,
            f"1 packet(s) of audio track 1 did not decode{FFMPEG}, but a flat clip export can take it "
            "from the sound files",
            None,
        ),
        (
            {"errors": FAILED, "error_count": 1},
            1.0,
            f"1 packet(s) of audio track 1 did not decode{FFMPEG}",
            f"its sound starts +1.000 s off the container's start time{FFMPEG}",
        ),
        (
            {"errors": FAILED, "error_count": 2},  # one not listed: it may be a change
            0.0,
            f"2 packet(s) of audio track 1 did not decode{FFMPEG}",
            f"2 packet(s) of audio track 1 did not decode{FFMPEG}",
        ),
        *(
            (
                {"errors": errors, "error_count": len(errors)},
                0.0,
                "the sound of audio track 1 changes its sample rate or channel layout during the "
                f"recording{FFMPEG}",
                "the sound of audio track 1 changes its sample rate or channel layout during the "
                f"recording{FFMPEG}",
            )
            for errors in (CHANGED, CHANGED * 3 + FAILED)
        ),
    ],
    ids=["did not decode", "and starts off", "not all listed", "changes", "changes and failed"],
)
def test_the_line_of_unusable_files_says_what_its_reader_does(track, shift, analysis, clips):
    """Only a frame that did not decode is called so (a change of rate or layout is sound that
    decoded), and the analysis is told a flat clip export still takes the sound from the files
    only when that export does (:func:`cutpoint.sound.for_clips`)."""
    files = sound.SoundFiles(Path(), shift, 20.0, (_track(**track),))
    info = media_info(container="mpegts")
    assert sound._unusable(files, info) == (analysis, False)
    assert sound._unusable(files, info, clips=True) == (clips, False)


def _segment(path: Path, seconds: int, channels: int, offset: int) -> bytes:
    args = ["-f", "lavfi", "-i", f"testsrc2=size=64x48:rate=25:duration={seconds}"]
    args += ["-f", "lavfi", "-i", f"sine=440:d={seconds}", "-c:v", "libx264", "-preset"]
    args += ["ultrafast", "-c:a", "aac", "-ar", str(RATE), "-ac", str(channels)]
    _ffmpeg(*args, "-output_ts_offset", str(offset), "-f", "mpegts", str(path))
    return path.read_bytes()


@pytest.mark.slow
@needs_ffmpeg
def test_sound_that_changes_channels_is_read_the_old_way(tmp_path, monkeypatch):
    """A TV-style ``.ts`` whose sound is mono for 4-6 s, stereo around it (MPEG-TS segments
    joined as they are). The files leave the mono frames out (another layout): that is sound
    the recording has, not damage, so its clips read the recording as before the files: the
    same commands as with them off, the mono sound there, no warning."""
    src = tmp_path / "switch.ts"
    parts = [(4, 2, 0), (2, 1, 4), (6, 2, 6)]
    src.write_bytes(b"".join(_segment(tmp_path / f"{k}.ts", *p) for k, p in enumerate(parts)))
    files = sound.ensure(src)
    assert files is not None and files.tracks[0].error_count  # the mono frames left out
    assert sound.usable(src) is None and sound.for_clips(src) is None
    calls: list[list[str]] = []
    real = encode.run

    def run(args, **kw):
        calls.append(list(args))
        return real(args, **kw)

    monkeypatch.setattr(encode, "run", run)
    said, warnings, got = _export(src, tmp_path / "clip.mp4", (3.0, 8.0))
    with_files, calls[:] = list(calls), []
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    _export(src, tmp_path / "off.mp4", (3.0, 8.0))

    assert not said.from_files and said.mark is None and warnings == []
    assert [c[:-1] for c in with_files] == [c[:-1] for c in calls]  # all but the output
    mono = got[round(1.3 * RATE) : round(2.7 * RATE)]  # 4.3-5.7 s of the recording
    assert np.sqrt(np.mean(mono**2)) > 0.01  # 0.0000 when the files are read
