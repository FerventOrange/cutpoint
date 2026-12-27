"""The timing map of a recording (#1978) and what :func:`cutpoint.tsrepair.check` makes of it.

The recordings are made here; a joined one is two parts joined byte by byte.
"""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import pytest

from _tsmedia import damage_timestamps, join_parts, make_recording
from conftest import needs_ffmpeg
from cutpoint import timing, tsrepair
from cutpoint.timing import read

FULL = (0, 4)
LATE = (2, 4)  # starts 2 s after the picture
SHORT = (0, 1)  # ends 3 s before it
WHOLE = (0, None)  # as long as the picture
PAUSED = (0, 0)  # silent from 1 s to 13 s: no packets there
WRAP_S = 2**33 / 90000  # where the clock of an MPEG-TS starts again at 0
# Damaged timestamps: (stream's PID, its nth packet, moved by seconds). ffmpeg corrects them away
# and back, so they make no copy.
DAMAGE = {
    "damaged": (256, 20, 3600),  # one picture 1 h ahead
    "damaged-back": (256, 300, -20),  # one picture back into what the sound has played
    "damaged-sound-back": (257, 150, -12),
}


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "video_s", "tracks", "joined", "jump", "plays_s", "copy"),
    [
        ("ts", 4, [FULL], None, None, 4, False),
        ("ts", 4, [LATE], None, None, 4, False),
        ("ts", 4, [SHORT, LATE], None, None, 4, False),
        ("ts", 4, [(2, 6)], None, None, 6, False),
        ("ts", 16, [PAUSED], None, None, 16, False),
        ("ts wrap", 4, [FULL], None, None, 4, False),
        ("ts damaged", 4, [FULL], None, None, 4, False),
        ("ts damaged-back", 40, [WHOLE], None, None, 40, False),
        ("ts damaged-sound-back", 40, [WHOLE], None, None, 40, False),
        ("ts", 4, [FULL], 0, -4, 8, True),
        ("ts", 4, [], 0, -4, 8, True),
        ("ts", 4, [SHORT, LATE], 0, -4, 8, True),
        ("ts", 4, [(2, 6)], 2, -2, 10, True),  # #1908; the length the file says is right
        ("ts", 4, [FULL], 3.9, -0.3, 8, False),
        ("ts", 4, [FULL], 9, None, 13, False),
        ("ts", 4, [FULL], 20, 16, 8, True),
        ("mpg", 4, [FULL, LATE], None, None, 4, False),
        ("mpg", 4, [SHORT, LATE], 0, -4, 8, True),
        ("mkv", 4, [SHORT, LATE], None, None, 4, None),
        ("mp4", 4, [SHORT, LATE], None, None, 4, None),
    ],
    ids=[
        "ts", "ts-late", "ts-short-and-late", "ts-sound-ends-last", "ts-pause", "ts-wrap", "ts-damaged",
        "ts-damaged-back", "ts-damaged-sound-back",
        "ts-joined", "ts-joined-no-sound", "ts-joined-short-and-late", "ts-joined-sound-ends-last",
        "ts-joined-back-0.3s", "ts-joined-gap-5s", "ts-joined-ahead-16s", "mpg-late",
        "mpg-joined-short-and-late", "mkv", "mp4",
    ],
)  # fmt: skip
def test_a_recordings_timing_and_whether_it_gets_a_copy(
    tmp_path, home, ext, video_s, tracks, joined, jump, plays_s, copy
):
    """``joined``: the clock the second part starts at (the first starts at 0); ``jump``: how far
    the timestamps jump there; ``copy``: the verdict of the check, None where it does not look.
    ``ts wrap``: the 33-bit clock wraps in the middle, which is no join; ``ts damaged...``: one
    packet's timestamps are off (:data:`DAMAGE`)."""
    ext, _, wrap = ext.partition(" ")
    off = {"wrap": WRAP_S - 3.4, "": 0.0}.get(wrap, 100.0)  # (the muxer adds 1.4 s)
    src = make_recording(tmp_path / f"a.{ext}", video_s, tracks, off=off)
    damaged = [0] * (1 + len(tracks))
    if wrap in DAMAGE:
        pid, nth, shift_s = DAMAGE[wrap]
        damage_timestamps(src, pid, nth, shift_s)
        damaged[pid - 256] = 2
    if joined is not None:
        second = make_recording(tmp_path / f"b.{ext}", video_s, tracks, off=joined)
        src = join_parts(tmp_path / f"joined.{ext}", src, second)

    found = read(src)
    verdict = tsrepair.check(src)

    assert [s.kind for s in found.streams] == ["video", *["audio"] * len(tracks)]
    video, *audio = found.streams
    starts = [s.start - video.start for s in audio]
    assert starts == pytest.approx([start for start, _ in tracks], abs=0.15)
    if joined is None:
        ends = [s.end - video.start for s in audio]
        assert ends == pytest.approx([end or video_s for _, end in tracks], abs=0.15)
    assert found.plays_s == pytest.approx(plays_s, abs=0.35)
    jumps = [0 if jump is None else 1] * len(found.streams)
    assert [len(s.jumps) for s in found.streams] == (damaged if wrap in DAMAGE else jumps)
    if jump is not None:
        assert video.jumped == pytest.approx(jump, abs=0.35)
    assert (verdict and verdict.remux) is copy
    if verdict:
        assert verdict.read_s == pytest.approx(found.plays_s, abs=0.001)
    if verdict and verdict.remux:  # (the way is only said with a copy)
        assert verdict.back is (jump is not None and jump < 0)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("parts", "plays_s", "jumps", "discontinuities"),
    [
        ([(4, [FULL], 100), (4, [FULL], 50), (4, [FULL], 108)], 12, [2, 2], 2),
        ([(16, [PAUSED], 100), (16, [PAUSED], 104)], 32, [1, 2], 1),
    ],
    ids=["ts-joined-back-and-return", "ts-joined-back-sound-paused"],
)  # fmt: skip
def test_a_clock_that_jumps_back_gets_a_copy_said_back(
    tmp_path, home, parts, plays_s, jumps, discontinuities
):
    """``parts``: ``(video_s, tracks, off)`` joined in order. ``back-and-return``: the second part
    is on another clock and the third returns to the first's exactly, so the jumps add up to 0
    (#1978). ``back-sound-paused``: the pause of the second part's sound ends past where the first
    part ended, which reads as a return of its clock; the picture's jump is the one reported."""
    recordings = [
        make_recording(tmp_path / f"{i}.ts", video_s, tracks, off=off)
        for i, (video_s, tracks, off) in enumerate(parts)
    ]
    src = join_parts(tmp_path / "joined.ts", *recordings)

    found = read(src)
    verdict = tsrepair.check(src)

    assert [len(s.jumps) for s in found.streams] == jumps
    assert found.plays_s == pytest.approx(plays_s, abs=0.35)
    assert verdict is not None
    assert (verdict.remux, verdict.back, verdict.discontinuities) == (True, True, discontinuities)
    assert verdict.read_s == pytest.approx(found.plays_s, abs=0.001)


def _packets(*dts: int, pts: int | None = 0, size: int = 100) -> list[SimpleNamespace]:
    """Picture packets at ``dts`` (time base 1/10 s), each shown ``pts`` after its decoding time
    and 1 long."""
    return [SimpleNamespace(dts=d, pts=None if pts is None else d + pts, duration=1, size=size,
                            time_base=Fraction(1, 10)) for d in dts]  # fmt: skip


def test_the_first_and_last_pictures_give_the_start_and_end_the_full_pass_finds():
    ends = timing._Ends()
    times = list(range(10))

    assert ends.read(_packets(0, 1, 2, 3), times, 0, 3, 10**6)
    assert ends.read(_packets(6, 7, 8, 9, pts=2), times, None, 10, 10**6, latest=7)
    assert (ends.start, ends.end, ends.used) == (0.0, 11 * 0.1 + 1 * 0.1, 700)  # as walk() sums


@pytest.mark.parametrize(
    ("packets", "at", "latest", "budget"),
    [
        (_packets(0, 2, 3), 0, None, 10**6),  # a packet the index lists is not read
        (_packets(0, 1, pts=None), 0, None, 10**6),  # no presentation time
        (_packets(0, 1), 0, None, 10**6),  # the read ends before the entry asked for
        (_packets(0, 1, 2, size=500), 0, None, 1000),  # more than allowed
        (_packets(8, 9), None, 6, 10**6),  # a seek that lands after the last keyframe (entry 6)
        (_packets(5, 6, 7, 8), None, 7, 10**6),  # a time the index does not have
    ],
)
def test_a_read_of_the_first_or_last_pictures_that_is_not_the_index_fails(
    packets, at, latest, budget
):
    times = [0, 1, 2, 3, 4, 6, 7, 8, 9]
    until = 3 if at == 0 else len(times)

    assert not timing._Ends().read(packets, times, at, until, budget, latest)


def _stream(times: list[int], *, frames: int | None = None, kind: str = "video",
            discard: int | None = None, pos: int = 0, duration: int | None = None,
            ) -> SimpleNamespace:  # fmt: skip
    """A stream with an index entry at each of ``times`` (time base 1/10 s), 10 bytes each."""
    entries = [SimpleNamespace(timestamp=t, pos=pos + 10 * i, size=10, is_discard=i == discard)
               for i, t in enumerate(times)]  # fmt: skip
    return SimpleNamespace(index_entries=entries, frames=len(times) if frames is None else frames,
                           time_base=Fraction(1, 10), type=kind, start_time=0,
                           duration=duration)  # fmt: skip


@pytest.mark.parametrize(
    ("stream", "why"),
    [
        (_stream([0, 1, 2]), ""),
        (_stream([0, 1, 101], kind="audio"), ""),  # 10 s: a pause the full pass keeps too
        (_stream([]), "0 entries for 0 packets"),
        (_stream([0, 1, 2], frames=0), "3 entries for 0 packets"),  # fragmented: no full index
        (_stream([0, 1, 2], pos=980), "past the end of the file"),
        (_stream([0, 2, 1]), "go back"),
        (_stream([0, 1, 102], kind="audio"), "a gap of over 10 s"),
        (_stream([0, 1, 2], discard=0), "leaves pictures out"),
        (_stream([0, 1, 2], kind="audio", discard=0), ""),  # sound is read whole either way
        (_stream([0, 1, 2], kind="audio", frames=3072), ""),  # PCM: its frames count samples
        (_stream([0, 1, 2], kind="audio", duration=102), ""),
        (_stream([0, 1, 2], kind="audio", duration=103), "ends over 10 s before"),
    ],
)
def test_an_index_that_cannot_stand_for_the_packets_is_named(stream, why):
    found = timing._index_doubt(stream, 1000)

    assert why in found if why else found == ""


def _program(jump_s: float | None = None, stray: str = "", delay: int = 0) -> list:
    """The packets (time base 1 ms) of a recording that starts at 200 s: 2 s of sound (32 ms
    packets) and of MPEG-2-like picture shown from 80 ms on (I0 P3 B1 B2 P6 B4 B5 ..., 40 ms
    each, shown ``delay`` ms later still), then, with ``jump_s``, 2 s more with the clock that
    far on (its sound first after the join, as in #2198). ``stray``: the picture whose time is
    out of place: ``"before"`` the last reference one before the join (as a demuxer stamps it,
    from the first picture after it), ``"after"`` the first one after it (100 s further on),
    ``"first"`` the first one of all (100 s on), ``"damaged"`` one in the middle (1 h ahead),
    ``"late <s>"`` that one shown ``<s>`` seconds after it is decoded."""
    starts = [200_000] if jump_s is None else [200_000, 202_000 + round(jump_s * 1000)]
    order = [0] + [f for k in range(3, 49, 3) for f in (k, k - 2, k - 1)]  # decoding order
    parts = []
    for t0 in starts:
        video = [[t0 + (i + 1) * 40, t0 + (f + 2) * 40 + delay, 40, 0] for i, f in enumerate(order)]
        sound = [[t0 + i * 32, t0 + i * 32, 32, 1] for i in range(63)]
        parts.append((video, sound))
    if stray == "before":
        parts[0][0][-3][1] = parts[1][0][0][0]  # (P48, then B46 and B47)
    if stray == "after":
        parts[1][0][0][1] += 100_000
    if stray == "first":
        parts[0][0][0][1] += 100_000
    if stray == "damaged":
        parts[0][0][20][1] += 3_600_000
    if stray.startswith("late "):
        parts[0][0][20][1] = parts[0][0][20][0] + round(float(stray[5:]) * 1000)
    return [SimpleNamespace(dts=d, pts=s, duration=n, time_base=Fraction(1, 1000), stream_index=i,
                            stream=SimpleNamespace(type=("video", "audio")[i]), size=0)
            for video, sound in parts
            for d, s, n, i in sorted(video + sound, key=lambda p: p[0])]  # fmt: skip


@pytest.mark.parametrize(
    ("jump_s", "stray", "delay", "jump", "plays_s"),
    [
        (100, "", 0, (202, 302), 4),
        (100, "before", 0, (202, 302), 4),
        (100, "after", 0, (202, 302), 4),
        (-100, "before", 0, (202, 102), None),  # (its start is the stray time, as before)
        (None, "", 667, None, 2.7),  # a long reorder (16 pictures at 24 fps)
        (None, "damaged", 0, None, 2),
        (None, "first", 0, None, 2),
        (None, "late 9.9", 0, None, 10.8),  # (its time counts, as before)
        (None, "late 10.1", 0, None, 2),
    ],
    ids=["joined", "joined-stray-before", "joined-stray-after", "joined-back-stray-before",
         "long-reorder", "damaged", "stray-first", "shown-9.9s-late", "shown-10.1s-late"],
)  # fmt: skip
def test_a_picture_stamped_far_from_where_it_is_decoded_hides_no_jump(
    jump_s, stray, delay, jump, plays_s
):
    """#2198: the demuxer stamped the last reference picture before a jump ahead with a time
    from after it, so the picture seemed to play over the join, the sound's jump read as a
    pause the picture played through and the picture's as one the sound played through: no
    jump. A time over 10 s after its own decoding time no longer counts for a stream's end, in
    the full pass and in the read of an MP4's first and last pictures alike."""
    packets = _program(jump_s, stray, delay)
    walker = timing.walk(SimpleNamespace(demux=lambda: iter(packets)))
    with pytest.raises(StopIteration) as done:
        while True:
            next(walker)
    found = done.value.value

    got = [[(round(j.before), round(j.after)) for j in s.jumps] for s in found.streams]
    assert got == [[jump] if jump else []] * 2  # (the picture's, the sound's)
    if plays_s is not None:
        assert found.plays_s == pytest.approx(plays_s, abs=0.1)
    if jump_s is None or jump_s > 0:  # (the read takes the latest end: the last part's here)
        video = [p for p in packets if p.stream_index == 0]
        ends = timing._Ends()
        assert ends.read(iter(video), [p.dts for p in video], 0, len(video), 10**9)
        assert ends.end == pytest.approx(found.streams[0].end)
