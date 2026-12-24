"""Which audio tracks of a source a clip export, and the analysis audio, mix.

Exports sum every audio track (``amix``, no normalisation), so a game track and a separate
mic track both keep their full level. Recorders such as OBS can also write the same mix to
several tracks; summing N copies comes out 20*log10(N) dB too loud and clips. The tracks of a
source are compared once on a few short windows spread across it (cached per source in its
cache folder, ``audio-tracks.json``), and a track whose sound another one has is left out of
the mix, whichever comes first: of a track that ends early and its longer copy, the copy stays
(#1889). Each clip then checks the left-out tracks again on its own span, in 1 s chunks, and
mixes one that has sound of its own anywhere in it (a mic callout between the windows), in
place of a track it has all the sound of. A track that is silent in every window is kept: it
adds nothing to the sum there, and it may carry sound elsewhere. It may copy another one there
too (a first track that ends before the first window), so such a source is also checked again.

Copies are told apart by the energy of their difference, not by correlation alone: AAC
coding noise of a re-encoded copy stays about 17 dB below the signal in every 1 s chunk
(measured: -16.6 dB at worst). With AAC, two encodes of slightly different input (a mic even
30 dB down) differ by about -11 dB, so the extra track stays; with lossless audio the
difference equals the extra content's level, so content 15 dB or more below the other track
in every 1 s chunk counts as a copy. Bit-identical copies (OBS) differ by nothing. Containers
round the times of a track (MKV to 1 ms), so a copy can be read up to 1 ms off its original,
by another amount at each read position: the difference is taken with the two aligned (#1897).
That finds copies no plain comparison found, so its limit is stricter, and no 50 ms of the
difference may stand out (a short word is little of a chunk's energy): a copy kept plays twice,
but a quiet voice left out is lost.

The analysis audio (:func:`cutpoint.ffmpeg_utils.extract_audio`) leaves copies out too, as
summed copies flatten its loudness peaks (#685): :func:`analysis_tracks` checks the left-out
tracks again across the whole source, as an export checks its clip's span.

The windows are read from the source's sound files when it has them
(:func:`cutpoint.sound.usable`, #1978), else with ffmpeg; the cached comparison records which
(``reader``) and one made with ffmpeg is made again once the sound files can be read.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from cutpoint import cache, sound, state
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import decode_tracks, probe

logger = logging.getLogger(__name__)

TRACKS_CACHE = "audio-tracks.json"
# 2: residual-energy test; 3: tracks compared by timestamp (#1761); 4: past the end of the
# shortest track, and both ways (#1889); 5: ``undecided`` lists the tracks; 6: copies up to
# 1 ms apart, and the first frame of a late one (#1897)
TRACKS_CACHE_VERSION = 6
WINDOWS = 6  # windows compared, spread evenly across the source
WINDOW_S = 3.0
SR = 8000  # band-limited: AAC coding noise sits mostly above 4 kHz
CHUNK_S = 1.0  # a clip's span is compared in chunks this long ...
CHUNK_HOP_S = 0.5  # ... overlapping by half, so a short callout is not split between two
MIN_WINDOW_S = 0.5  # a window decoding shorter than this (read error, end of file) is skipped
ANALYSIS_SPAN_S = 300.0  # the whole source is checked again in spans this long (8 kHz decode)
SILENT_DB = -60.0  # RMS (dBFS) below this is silence: no evidence either way
MAX_RESIDUAL_DB = -15.0  # copies: energy of their difference this far below the louder ...
MAX_LEVEL_DB = 0.5  # ... and their levels differ by at most this much, in every window
MAX_ALIGNED_DB = -21.0  # aligned: this over the chunk keeps a voice all through it at -20 dB ...
MAX_FRAME_DB = -18.0  # ... and this in every short frame keeps a 0.1 s burst at -18 dB
FRAME_S = 0.05  # length of those frames, one every half of it
FRAME_FLOOR_DB = -10.0  # a frame's level counts as at least this, relative to the chunk's
MAX_SHIFT_S = 0.001  # copies are at most this far apart in time (and half a sample at SR)
MIN_ALIGN_S = 0.1  # sound shorter than this is compared as it is, not aligned
QUIET_START = 0.1  # the first AAC frame of a late track: under this part of the other's RMS
END_SLACK_S = 0.1  # copies that end at most this far apart (a few frames) are still copies
END_EDGE_S = 0.05  # not compared before an end the other track lacks: the last AAC frame differs
MIN_CUT_S = 0.005  # sound past the other track's end shorter than this is a rounding of samples


class _Compared(NamedTuple):
    """The comparison of a whole source."""

    tracks: tuple[int, ...]  # the tracks kept
    check: bool  # spans are compared again: a track was left out, or ``undecided`` is not empty
    undecided: tuple[int, ...] = ()  # :attr:`_Pairs.undecided` of the windows (all in ``tracks``)
    failed: tuple[float, ...] = ()  # starts of the windows that did not decode in this run


# (path, size, mtime_ns, streams) -> _Compared of the source, None when nothing could be compared;
# with (start, duration) or "analysis" added -> kept tracks of a clip span or the analysis audio;
# the INFO lines are logged once per source and span
_KEPT: dict[tuple, Any] = state.register_container(__name__, "_KEPT", {})


def same_window(a: np.ndarray, b: np.ndarray, strict: bool = False) -> bool | None:
    """Whether two tracks' samples of one window are copies of each other.

    Args:
        a: Samples of one track.
        b: Those of the other one.
        strict: Hold the two as they are to :func:`_close` too, not only once aligned.

    Returns:
        True when both have sound, their levels differ by at most :data:`MAX_LEVEL_DB` and
        the energy of ``a - b``, relative to the louder one's, is at most
        :data:`MAX_RESIDUAL_DB`, or the two are :func:`_close` once :func:`_aligned`; None when
        both are silent; False otherwise (only one of them silent included).
    """
    energy = [float(np.mean(x * x)) for x in (a, b)]
    levels = [10 * np.log10(e + 1e-24) for e in energy]
    loud = [db >= SILENT_DB for db in levels]
    if not any(loud):
        return None
    if not all(loud) or abs(levels[0] - levels[1]) > MAX_LEVEL_DB:
        return False
    if _close(a, b) if strict else _residual_db(a, b) <= MAX_RESIDUAL_DB:
        return True
    moved = _aligned(a, b)
    return moved is not None and _close(*moved)


def _residual_db(a: np.ndarray, b: np.ndarray) -> float:
    """Energy of ``a - b`` relative to the louder of the two (dB)."""
    loudest = max(float(np.mean(a * a)), float(np.mean(b * b)), 1e-24)
    return float(10 * np.log10(float(np.mean((a - b) ** 2)) / loudest + 1e-24))


def _close(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether the energy of ``a - b`` is at most :data:`MAX_ALIGNED_DB` of the louder of the two,
    and at most :data:`MAX_FRAME_DB` in every frame of :data:`FRAME_S` (the last one ends with the
    sound). A frame's level is at least :data:`FRAME_FLOOR_DB` of the whole."""
    if _residual_db(a, b) > MAX_ALIGNED_DB:
        return False
    size = min(len(a), int(FRAME_S * SR))
    starts = np.append(np.arange(0, len(a) - size, max(1, size // 2)), len(a) - size)
    sums = [np.concatenate([[0.0], np.cumsum(x * x)]) for x in (a - b, a, b)]
    diff, *levels = (c[starts + size] - c[starts] for c in sums)
    floor = max(c[-1] for c in sums[1:]) / len(a) * size * 10 ** (FRAME_FLOOR_DB / 10)
    return bool(np.all(diff <= np.maximum(*levels).clip(floor) * 10 ** (MAX_FRAME_DB / 10)))


def _aligned(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """``a`` and ``b`` moved to where it fits ``a`` best, in fractions of a sample, both without
    the edges the move spoils; None when that is not within :data:`MAX_SHIFT_S`."""
    n, up = len(a), 4
    if n < MIN_ALIGN_S * SR:
        return None
    size = 2 * n  # zeros after the sound, so that its end does not wrap around to its start
    fa, fb = np.fft.rfft(a, size), np.fft.rfft(b, size)
    fit = np.fft.irfft(fa * np.conj(fb), size * up)
    most = int((MAX_SHIFT_S * SR + 0.5) * up)
    near = fit[np.arange(-most, most + 1)]
    i = int(np.argmax(near))
    if i in (0, 2 * most):  # the best fit is further away
        return None
    left, mid, right = near[i - 1 : i + 2]
    curve = left - 2 * mid + right
    top = 0.5 * (left - right) / curve if curve else 0.0  # of the parabola through the three
    shift = (i - most + top) / up
    turn = np.exp(-2j * np.pi * np.fft.rfftfreq(size) * shift)
    edge = 2 * int(MAX_SHIFT_S * SR)
    return a[edge:-edge], np.fft.irfft(fb * turn, size)[edge : n - edge]


def _sound(x: np.ndarray) -> bool:
    """Whether ``x`` has samples and is not silent (:data:`SILENT_DB`)."""
    return bool(len(x)) and 10 * np.log10(float(np.mean(x * x)) + 1e-24) >= SILENT_DB


def _quiet_start(x: np.ndarray, y: np.ndarray) -> int:
    """How many of the first samples of ``y`` are far below ``x`` (:data:`QUIET_START`), in steps
    of 2.5 ms; 0 when all of them are."""
    step = SR // 400
    steps = y[: len(y) // step * step].reshape(-1, step)
    loud = np.mean(steps**2, axis=1) > QUIET_START**2 * float(np.mean(x * x))
    return int(np.argmax(loud)) * step if len(loud) else 0


class _Pairs:
    """What the windows compared so far say of each ordered pair ``(k, j)`` of tracks: is the
    sound of track ``j`` also in track ``k``?

    :func:`cutpoint.ffmpeg_utils.decode_tracks` pads a track with exact zeros before its start
    and after its end. Those samples are not sound ``k`` would have to hold, so a pair is
    compared from the first to the last sample of ``j`` that is not 0, whatever the container
    says about its start; a window where ``j`` is silent is undecided.

    When less than :data:`MIN_WINDOW_S` is left after the start of ``j``, a difference counts
    only until a later window compares the pair over more: the first samples of a late copy
    can differ, but sound at the very end of a span is in no later window.

    The first AAC frame of a late track is almost silent: when a pair differs, it is compared
    again without the first samples of ``j`` (up to :data:`END_EDGE_S`) that are far below ``k``
    (:data:`QUIET_START`). That is sound ``j`` lacks; of its own, only sound more than 20 dB
    under ``k`` there is passed over, in its first 50 ms at most.

    Attributes:
        n: Number of tracks (0 before the first window).
        same: Pairs with a window where ``k`` has the sound of ``j`` (:func:`same_window`).
        lacks: Pairs with a window where it does not.
        short: Pairs that differ in a short rest, no longer one compared since.
        cut: Pairs where ``j`` goes on up to :data:`END_SLACK_S` after the end of ``k``.
        heard: Tracks with sound in a window.
    """

    def __init__(self) -> None:
        self.n = 0
        self.same: set[tuple[int, int]] = set()
        self.lacks: set[tuple[int, int]] = set()
        self.short: set[tuple[int, int]] = set()
        self.cut: set[tuple[int, int]] = set()
        self.heard: set[int] = set()

    @property
    def settled(self) -> bool:
        """Every track has sound each other one lacks: no later window changes that."""
        return self.n > 0 and len(self.lacks) == self.n * (self.n - 1)

    @property
    def undecided(self) -> tuple[int, ...]:
        """The tracks silent in every window: each may still copy another one elsewhere."""
        known = self.same | self.lacks | self.short
        return tuple(
            j for j in range(self.n) if any(k != j and (k, j) not in known for k in range(self.n))
        )

    def add(self, w: np.ndarray) -> None:
        """Compare the window ``w`` (``(tracks, samples)`` floats)."""
        self.n, size = w.shape
        sound = [np.flatnonzero(x) for x in w]
        spans = [(int(i[0]), int(i[-1]) + 1) if len(i) else (size, 0) for i in sound]
        for j in range(self.n):
            if _sound(w[j][slice(*spans[j])]):
                self.heard.add(j)
            for k in range(self.n):
                if j != k and (k, j) not in self.lacks and spans[j][1]:
                    self._compare(k, j, w[k], w[j], spans[k], spans[j])

    def _compare(
        self,
        k: int,
        j: int,
        x: np.ndarray,
        y: np.ndarray,
        in_k: tuple[int, int],
        in_j: tuple[int, int],
    ) -> None:
        """Compare the samples ``y`` of ``j`` with ``x`` of ``k``; ``in_k`` and ``in_j``: where
        each has its first sample that is not 0, and the end of its last."""
        slack, edge = int(END_SLACK_S * SR), int(END_EDGE_S * SR)
        start, stop = in_j
        short = len(y) - start < MIN_WINDOW_S * SR
        before = y[start:stop][: max(0, in_k[0] - start)]  # ``k`` has not started yet
        after = y[start:stop][max(0, in_k[1] - start) :]  # it has ended
        verdict: bool | None = None
        if any(len(part) > slack and _sound(part) for part in (before, after)):
            verdict = False
        else:
            if len(after) > MIN_CUT_S * SR and _sound(after):
                self.cut.add((k, j))
            end = min(stop, in_k[1]) - (edge if stop != in_k[1] else 0)
            if start == 0 and end < slack:
                return  # only the end of ``j``: the window before this one compared it
            if end <= start:
                end = stop  # a sound shorter than the edge
            if _sound(y[start:end]):
                verdict = same_window(x[start:end], y[start:end])
            if verdict is False:
                quiet = _quiet_start(x[start:end][:edge], y[start:end][:edge])
                if quiet:
                    rest = slice(start + quiet, end)
                    verdict = same_window(x[rest], y[rest], strict=True)
        if not short:
            self.short.discard((k, j))
        if verdict:
            self.same.add((k, j))
        elif verdict is False:
            (self.short if short else self.lacks).add((k, j))

    def choose(self, known: tuple[int, ...] | None = None) -> tuple[int, ...]:
        """The tracks to mix: every track but those whose sound a mixed one has.

        Of two tracks with the same sound the one that goes on longer stays, else the first.
        ``known``: the choice made for the whole source, when the windows are those of a span
        of it. A track left out there comes back only where it has sound each of the ``known``
        ones lacks (silence proves no difference).
        """
        lacks = self.lacks | self.short
        copies = self.same - lacks
        every = {(k, j) for k in range(self.n) for j in range(self.n)}
        held = copies if known is None else every - lacks  # (k, j): ``k`` will do for ``j``
        kept = list(range(self.n) if known is None else known)
        if known is not None:
            kept += [
                j
                for j in range(self.n)
                if j not in known and all((k, j) in lacks | self.cut for k in known)
            ]
        for pairs in (copies - self.cut, copies):  # first those that lose no sound at all
            for j in sorted(kept, reverse=True):
                if any((k, j) in pairs for k in kept):
                    kept.remove(j)
        for j in range(self.n):  # a copy of a copy can differ too much from the track mixed
            if j not in kept and not any((k, j) in held for k in kept):
                kept.append(j)
        return tuple(sorted(kept))


def kept_tracks(windows: Iterable[np.ndarray], pairs: _Pairs | None = None) -> tuple[int, ...]:
    """Tracks to mix, given decoded windows (each ``(tracks, samples)`` floats, read once).

    A track is left out when one that is mixed has its sound (:func:`same_window`) in every
    window where it has any, with at least one such window, whichever of the two comes first.
    ``pairs``: gets what the windows say of each pair of tracks.
    """
    pairs = _Pairs() if pairs is None else pairs
    for w in windows:
        pairs.add(w)
    return pairs.choose()


def chunks(pcm: np.ndarray) -> Iterator[np.ndarray]:
    """:data:`CHUNK_S` chunks (every :data:`CHUNK_HOP_S`) of ``int16`` ``(tracks, samples)``
    as -1..1 floats; the last ones, at the end of the span, are shorter. Chunks shorter than
    :data:`MIN_WINDOW_S` are left out."""
    size, hop = int(CHUNK_S * SR), int(CHUNK_HOP_S * SR)
    for c in range(0, pcm.shape[1], hop):
        part = pcm[:, c : c + size]
        if part.shape[1] >= MIN_WINDOW_S * SR:
            yield part.astype(np.float64) / 32768.0


def window_starts(duration: float) -> list[float]:
    """Start times (s) of the compared windows: :data:`WINDOWS` spread across ``duration``
    (fewer, overlapping windows merged, for a source shorter than that)."""
    w = min(WINDOW_S, duration)
    starts = {
        round(max(0.0, min(duration - w, (i + 0.5) * duration / WINDOWS - w / 2)), 3)
        for i in range(WINDOWS)
    }
    return sorted(starts)


def _detect(src: Path, streams: int, duration: float) -> _Compared | None:
    """:func:`kept_tracks` of ``src``; None when no window could be decoded (or had sound)."""
    w = min(WINDOW_S, duration)
    windows, failed = [], []
    for t in window_starts(duration):
        try:
            pcm = decode_tracks(src, streams, sr=SR, start=t, duration=w, timeout=60)
        except FFmpegError as err:  # one attempt each: never retry a bad spot
            logger.debug("track compare window %.1fs of %s failed: %s", t, src.name, err)
            failed.append(t)
            continue
        if pcm.shape[1] >= MIN_WINDOW_S * SR and pcm.any():  # all zeros: nothing was read there
            windows.append(pcm.astype(np.float64) / 32768.0)
    if not windows:
        return None
    pairs = _Pairs()
    kept = kept_tracks(windows, pairs)
    undecided = pairs.undecided
    return _Compared(kept, len(kept) < streams or bool(undecided), undecided, tuple(failed))


def export_tracks(
    src: Path,
    streams: int,
    duration: float | None = None,
    span: tuple[float, float] | None = None,
) -> tuple[int, ...]:
    """Audio tracks of ``src`` a clip export mixes: all ``streams`` but duplicates.

    The comparison of the whole source is cached per source (path, size, modification
    time). Without a source file to compare (missing, or no window decodes) every track is
    mixed, as before. A track it leaves out is checked again on the clip's whole ``span``,
    in :func:`chunks`, and mixed when it has sound of its own in any of them: a mic track that
    copies the game track except where the player talks keeps that talk. So is a track silent in
    every compared window, which may copy another one in the span.

    Args:
        src: Source video (the file actually read).
        streams: Its number of audio tracks (:attr:`~cutpoint.ffmpeg_utils.MediaInfo.audio_streams`).
        duration: Its length (s); probed when needed and not given.
        span: ``(start, duration)`` (s) of the clip exported from it, if any.
    """
    every = tuple(range(streams))
    if streams < 2:
        return every
    key = _key(src, streams)
    if key is None:
        return every
    compared = _compared(key, src, streams, duration)
    if compared is None:
        return every
    kept = compared.tracks
    if span is None or not compared.check:
        return kept
    start, dur = round(span[0], 3), round(span[1], 3)
    skey = (*key, start, dur)
    on_span = _KEPT.get(skey)
    if on_span is None:
        on_span = _KEPT[skey] = _confirm_on_span(src, streams, kept, start, dur)[0]
    return on_span


def analysis_tracks(src: Path, streams: int, duration: float) -> tuple[int, ...] | None:
    """Audio tracks of ``src`` its analysis audio mixes: :func:`export_tracks` of the whole
    source, each left-out track checked again across all of it (in :func:`chunks`, spans of
    :data:`ANALYSIS_SPAN_S`, stopping once every track has sound the others lack) and mixed when
    it has sound of its own anywhere, so a mic that talks only between the compared windows is
    transcribed. A track silent in every compared window is checked too, and left out when it
    copies another one; when it is silent in the whole source, exports need not check it again.

    A span silent on both tracks of a pair proves no difference, so it brings no track back.
    The result is cached with the comparison (``audio-tracks.json``, key ``analysis``), unless
    a span failed to decode (then only for this run, so the next one checks again); a source
    keeping every track, each with sound in a window, costs nothing more. Returns None when nothing could be compared (no
    file, no window decoded): the caller decides what to mix.

    Args:
        src: Source video (the file actually read).
        streams: Its number of audio tracks.
        duration: Its length (s).
    """
    if streams < 2:
        return tuple(range(streams))
    key = _key(src, streams)
    compared = None if key is None else _compared(key, src, streams, duration)
    if key is None or compared is None:
        return None
    kept = compared.tracks
    if not compared.check:
        return kept
    akey = (*key, "analysis")
    found = _cached_analysis(akey, src, streams, kept)
    if found is not None:
        return found
    cfile = cache.source_dir(src) / TRACKS_CACHE
    pairs, ok = _Pairs(), True
    start = 0.0
    while start < duration and not pairs.settled:
        dur = min(ANALYSIS_SPAN_S, duration - start)
        ok = _compare_span(pairs, src, streams, round(start, 3), dur) and ok
        start += ANALYSIS_SPAN_S - CHUNK_S  # overlap: a callout at the seam is not split
    if not ok:  # the windows were read: what they say of the part that was not still counts
        for t in window_starts(duration):
            if pairs.settled:
                break
            if t not in compared.failed:
                _compare_span(pairs, src, streams, t, min(WINDOW_S, duration))
    tracks = pairs.choose(kept)
    if not ok:  # a track may have sound of its own in the part not read
        lost = set(tracks) < set(kept)
        tracks = kept if lost else tuple(sorted({*tracks, *compared.undecided}))
    if tracks != kept:
        _log_choice(f"Audio of {src.name}, the whole source", kept, tracks)
    cached = cache.load_json(cfile) or {}
    all_kept = len(tracks) == len(kept) == streams
    if ok and all_kept and pairs.heard.isdisjoint(compared.undecided):
        _KEPT[key] = _Compared(kept, False)  # silent in the whole source: nothing left to check
        cached.pop("undecided", None)
    if ok and cached.get("tracks") == list(kept):  # still the comparison it was made from
        cache.save_json(cfile, {**cached, "analysis": list(tracks)})
    _KEPT[akey] = tracks
    return tracks


def window_tracks(
    src: Path, streams: int, duration: float, span: tuple[float, float]
) -> tuple[int, ...]:
    """Audio tracks of ``src`` a window decoded in place of the analysis audio mixes: the
    cached :func:`analysis_tracks` when there are any, else :func:`export_tracks` of the
    window ``span`` (``(start, duration)``, s), so a short window never decodes the whole
    source.

    Args:
        src: Source video (the file actually read).
        streams: Its number of audio tracks.
        duration: Its length (s).
        span: The window.
    """
    key = _key(src, streams) if streams >= 2 else None
    compared = None if key is None else _compared(key, src, streams, duration)
    if key is not None and compared is not None and compared.check:
        found = _cached_analysis((*key, "analysis"), src, streams, compared.tracks)
        if found is not None:
            return found
    return export_tracks(src, streams, duration, span)


def _cached_analysis(
    akey: tuple, src: Path, streams: int, kept: tuple[int, ...]
) -> tuple[int, ...] | None:
    """:func:`analysis_tracks` memoised under ``akey`` or cached on disk (made from the
    comparison ``kept``); None when there is neither."""
    if akey in _KEPT:
        return _KEPT[akey]
    cached = cache.load_json(cache.source_dir(src) / TRACKS_CACHE) or {}
    found = cached.get("analysis")
    if not (
        cached.get("tracks") == list(kept)
        and isinstance(found, list)
        and found
        and all(isinstance(i, int) and 0 <= i < streams for i in found)
    ):
        return None
    _KEPT[akey] = tuple(sorted(found))
    return _KEPT[akey]


def _key(src: Path, streams: int) -> tuple | None:
    """Memo key of ``src`` (path, size, mtime, streams, the reader of :func:`_reader`); None
    when it cannot be read."""
    try:
        st = Path(src).stat()
    except OSError:
        return None
    return (str(src), st.st_size, st.st_mtime_ns, streams, _reader(src)["reader"])


def _reader(src: Path) -> dict[str, Any]:
    """What the windows of ``src`` are read with, as the cached comparison records it: its
    sound files (with their version) when :func:`cutpoint.ffmpeg_utils.decode_tracks` reads
    them (:func:`cutpoint.sound.for_windows`), else ffmpeg."""
    if sound.for_windows(src) is not None:
        return {"reader": "sound", "sound": sound.VERSION}
    return {"reader": "ffmpeg"}


def _compared(key: tuple, src: Path, streams: int, duration: float | None) -> _Compared | None:
    """:func:`_source_tracks`, memoised under ``key`` (a failed comparison too)."""
    if key not in _KEPT:
        _KEPT[key] = _source_tracks(src, streams, duration)
    return _KEPT[key]


def _confirm_on_span(
    src: Path, streams: int, kept: tuple[int, ...], start: float, dur: float
) -> tuple[tuple[int, ...], bool]:
    """The tracks to mix in ``[start, start + dur]`` given those ``kept`` of the whole source
    (:meth:`_Pairs.choose`), and whether the span decoded (False: ``kept`` unchanged)."""
    pairs = _Pairs()
    ok = _compare_span(pairs, src, streams, start, dur)
    tracks = pairs.choose(kept)
    if tracks != kept:
        _log_choice(f"Audio of {src.name} at {start:.1f}s", kept, tracks)
    return tracks, ok


def _compare_span(pairs: _Pairs, src: Path, streams: int, start: float, dur: float) -> bool:
    """Add ``[start, start + dur]`` of ``src`` to ``pairs``, in :func:`chunks`; False when it
    did not decode."""
    try:
        pcm = decode_tracks(src, streams, sr=SR, start=start, duration=dur, timeout=max(60, dur))
    except FFmpegError as err:
        logger.debug("track compare of %s at %.1fs failed: %s", src.name, start, err)
        return False
    if not pcm.shape[1]:
        return True
    # chunks() skips a piece this short, but a whole span of it still has sound to keep
    short = pcm.shape[1] < MIN_WINDOW_S * SR
    for part in [pcm.astype(np.float64) / 32768.0] if short else chunks(pcm):
        pairs.add(part)
    return True


def _log_choice(where: str, kept: tuple[int, ...], tracks: tuple[int, ...]) -> None:
    """Log that other ``tracks`` are mixed than those ``kept`` of the whole source."""
    if set(tracks) - set(kept):
        why = "a track left out has sound of its own here"
    else:
        why = "tracks with the same sound here"
    logger.info(
        "%s: %s; mixing track%s %s",
        where,
        why,
        "s" if len(tracks) > 1 else "",
        ", ".join(str(i + 1) for i in tracks),
    )


def _source_tracks(src: Path, streams: int, duration: float | None) -> _Compared | None:
    """:func:`kept_tracks` of the whole source (cached in its cache folder, with the
    ``undecided`` tracks if any); None when nothing could be compared (memoised by the caller,
    not cached on disk)."""
    cfile = cache.source_dir(src) / TRACKS_CACHE
    cached = cache.load_json(cfile)
    reader = _reader(src)
    if (
        cached
        and cached.get("version") == TRACKS_CACHE_VERSION
        and cached.get("streams") == streams
        and isinstance(cached.get("tracks"), list)
        # read with ffmpeg: made again once from the sound files; else kept, whatever made it
        and (reader["reader"] != "sound" or all(cached.get(k) == v for k, v in reader.items()))
    ):
        kept = tuple(cached["tracks"])
        undecided = tuple(cached.get("undecided", ()))
        found = _Compared(kept, len(kept) < streams or bool(undecided), undecided)
    else:
        try:
            length = duration if duration is not None else probe(src).duration
        except FFmpegError as err:
            logger.debug("track compare of %s: probe failed: %s", src.name, err)
            return None
        found = _detect(src, streams, length)
        if found is None:
            logger.debug("track compare of %s: no window decoded; mixing every track", src.name)
            return None
        kept = found.tracks
        record = {"version": TRACKS_CACHE_VERSION, "streams": streams, "tracks": list(kept)}
        record |= reader
        if found.undecided:
            record["undecided"] = list(found.undecided)
        cache.save_json(cfile, record)
    if len(kept) < streams:
        logger.info(
            "Audio of %s: %d of %d tracks duplicate another and are left out; mixing track%s %s",
            src.name,
            streams - len(kept),
            streams,
            "s" if len(kept) > 1 else "",
            ", ".join(str(i + 1) for i in kept),
        )
    return found
