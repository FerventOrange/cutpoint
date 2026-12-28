"""Joined MPEG-TS and MPEG-PS recordings whose timestamps jump (#1052).

A recording joined from several (OBS, a camera or a capture card restarting its clock, or
files concatenated byte by byte) can have timestamps that jump back to zero, or far ahead, at
each join. ffprobe then reports the time from the first to the last timestamp, so the file
looks shorter (or longer) than it plays, while ffmpeg corrects the jumps in every decode: the
analysis WAV and its transcript run on ffmpeg's clock, but the analysis would stop at the
probed length and a seek past a join would find nothing.

Such a source gets a stream copy (video and audio, no re-encode) remuxed into its cache folder
(:func:`copy_kind`: ``timeline.mpg`` for an MPEG-PS whose codecs a program stream can hold,
``timeline.mkv`` otherwise and when that one fails), on ffmpeg's clock, and checked before it
counts (:func:`copy_fault`); :func:`cutpoint.stage.staged_path` then reads that copy instead of the
recording (the analysis and the clips alike), while every project file keeps the original path.
The jumps come from the recording's timing map (:mod:`cutpoint.timing`), read once from its
packets. The verdict is cached per source as ``timeline.json``; the copies are listed in
``<cache>/timeline-index.json`` and kept until the cache is cleared. When no copy can be made the
verdict keeps where the first join is and why (:func:`refusal`): ``cutpoint clips`` refuses the
clips that reach it, or every clip from the first time that occurs again after a jump back
(#2197).
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import time
import uuid
from collections.abc import Collection, Generator, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from cutpoint import cache, folders, jsonout, procs, sound, stage, state, timing
from cutpoint.config import remap_source, source_path
from cutpoint.errors import FFmpegError, FolderBusyError
from cutpoint.ffmpeg_utils import (
    KEY_REORDER_S,
    TS_CONTAINERS,
    MediaInfo,
    ffprobe_json,
    probe,
    run_progress,
)

logger = logging.getLogger(__name__)

# 2: from the timing map, not ffmpeg's progress (#1908); 3: a clock that jumps and returns (#1978);
# 4: a jump ahead with a picture before it stamped after it (#2198)
VERSION = 4
TIMELINE_FILE = "timeline.json"  # in the source's cache folder: the verdict
# The key of TIMELINE_FILE that a copy which could not be made adds (:func:`refusal`); the next
# copy made writes the file without it
REFUSED = "refused"
WHY_CHARS = 160  # of why the copy could not be made, as kept for the refusal


@dataclass(frozen=True)
class CopyKind:
    """A kind of stream copy: ``timeline.<ext>`` in the source's cache folder, written by the
    ffmpeg muxer ``muxer``; while it is written, ``timeline.<pid>.<8 hex>.part.<ext>``."""

    ext: str
    muxer: str

    @property
    def file(self) -> str:
        return f"timeline.{self.ext}"

    @property
    def part_glob(self) -> str:
        return f"timeline.*.part.{self.ext}"


MATROSKA = CopyKind("mkv", "matroska")  # of a source that is no MPEG-PS, and every copy before
PROGRAM_STREAM = CopyKind("mpg", "mpeg")  # of an MPEG-PS (#2197)
# Not written yet (a clip of such a copy is not right yet), so not looked for: a ``timeline.ts`` is
# any other file of the folder
TRANSPORT_STREAM = CopyKind("ts", "mpegts")
# The kinds a copy in a cache folder is recognised as (found, kept, its parts cleaned), looked
# for in this order: a Matroska copy made before a source got another kind is still found first
# (it is kept, not made again); a new copy removes those of the other kinds (:func:`_make_copy`)
COPY_KINDS = (MATROSKA, PROGRAM_STREAM)
COPY_FILE = MATROSKA.file  # in the source's cache folder: the stream copy of a source not MPEG-PS
# The codecs the ``mpeg`` muxer writes (libavformat's mpegenc: it refuses any other sound, such as
# AAC, and would write any other picture as MPEG video); a program stream with another one gets a
# Matroska copy, as one whose copy as a program stream fails (:data:`_FALLBACK`)
PS_VIDEO = ("mpeg1video", "mpeg2video", "h264")
PS_AUDIO = ("mp1", "mp2", "mp3", "ac3", "dts", "pcm_dvd", "pcm_s16be", "mlp", "truehd")
_FALLBACK = {PROGRAM_STREAM: MATROSKA}
# Containers whose probed length libavformat takes from the first and last timestamp
# (ffprobe's format_name, first name)
CONTAINERS = TS_CONTAINERS
JUMPED_S = 1.0  # timestamp jumps of a stream that add up to this much make a copy
HELD_S = 1.0  # as does a stretch this long on a clock JUMPED_S or more off (#1978)
FREE_FACTOR = 1.05  # free space the copy needs, times the source's size
_DISCONTINUITY = re.compile(r"timestamp discontinuity[^\n]*?: (-?\d+), new offset")  # in us
_EXTS = "|".join(re.escape(k.ext) for k in COPY_KINDS)
_PART = re.compile(rf"timeline\.(\d+)\.[0-9a-f]{{8}}\.part\.(?:{_EXTS})")
# What a source keeps of its cache when it is first marked for a copy: the audio and what is
# made of it come out the same from the copy (ffmpeg put the audio on the container's clock when
# it was extracted, the video read with it so audio that starts late keeps its delay, as in the
# copy; audio16k-clock.json says so: a WAV without it, or of an older version, is checked again,
# #1056, #1064)
_KEPT = ("audio16k.wav", "audio16k-tracks.json", "audio16k-clock.json", "loudness.json",
         "transcript-*.json",
         "fallback-transcript-*.json", timing.MAP_FILE, TIMELINE_FILE,
         *(k.file for k in COPY_KINDS), *(k.part_glob for k in COPY_KINDS),
         ".timeline.cutpoint-lock")  # fmt: skip

# (stage key, copy size) of the copies this process has logged (`edit` runs the analysis and
# the clips, a `cutpoint ui` many reads: the INFO line comes once)
_REPORTED: set[tuple[str, int]] = state.register_container(__name__, "_REPORTED", set())
# stage key -> the message of the copy that failed this run: not tried again (a copy that
# appears halfway would drop the caches this run wrote), the warning code still reported
_FAILED: dict[str, str] = state.register_container(__name__, "_FAILED", {})
# cache folder -> the refusal of a copy that failed this run, also when saving it failed (a
# full cache disk); a copy made lifts it
_REFUSED: dict[str, Refusal] = state.register_container(__name__, "_REFUSED", {})


@dataclass(frozen=True)
class Verdict:
    """What the timestamps of a source say.

    Attributes:
        discontinuities: Timestamp jumps (joins).
        probed_s: Length ffprobe reports (s).
        read_s: Length the source plays (s), with the jumps taken out.
        remux: Whether the source is read through a stream copy.
        back: Whether its timestamps jump back (else ahead).
    """

    discontinuities: int
    probed_s: float
    read_s: float
    remux: bool
    back: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "discontinuities": self.discontinuities,
            "probed_s": round(self.probed_s, 3),
            "read_s": round(self.read_s, 3),
            "remux": self.remux,
            "back": self.back,
        }

    @classmethod
    def from_json(cls, data: Any) -> Verdict | None:
        """The verdict stored in ``data``. One of an older version counts only when it asked for
        a copy: projects have their times on that copy, while one that asked for none may be
        wrong (#1908; version 2 missed a clock that jumps and returns, #1978; version 3 a jump
        ahead with a picture before it stamped after it, #2198)."""
        if not isinstance(data, dict):
            return None
        version = data.get("version")
        if version != VERSION and not (version in (1, 2, 3) and data.get("remux") is True):
            return None
        try:
            probed_s, read_s = float(data["probed_s"]), float(data["read_s"])
            return cls(
                int(data["discontinuities"]),
                probed_s,
                read_s,
                bool(data["remux"]),
                bool(data.get("back", read_s > probed_s)),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def record(self) -> dict[str, Any]:
        """The ``timeline`` entry of a source in highlights.json."""
        return {
            "remuxed": True,
            "probed_s": round(self.probed_s, 3),
            "read_s": round(self.read_s, 3),
            "discontinuities": self.discontinuities,
        }


@dataclass(frozen=True)
class Refusal:
    """The clips of a recording whose stream copy could not be made are refused from ``from_s``
    (s, from the file's start, where its clips are planned), because of ``why`` (#2197): its
    first join, where readings of it start to differ. Before it every reading agrees only where
    no time occurs again: ``repeats``, a jump back brought times before the join back, and a
    seek to one can land after the join, so ``from_s`` is the earliest such time (0: all of
    it). ``known`` False: where the join is could not be read (no timing map), so every clip
    is refused (``from_s`` 0)."""

    from_s: float
    why: str
    known: bool = True
    repeats: bool = False

    def warn(self, name: str, source: str, log: logging.Logger, *, left: str = "") -> None:
        """The ``clip_after_join_refused`` warning for the clip ``name`` of ``source``.
        ``left``: what ``extend`` did with the clip instead (it was not re-exported)."""
        recording = source_path(source).name
        then = "of that recording"
        if not self.known:
            where = f"where the first join of {recording} is could not be read"
        elif self.repeats and self.from_s <= 0:
            where = (
                f"the timestamps of {recording} start over at its first join, so no place in "
                "it can be found reliably"
            )
        elif self.repeats:
            where = (
                f"it reaches {self.from_s:.2f} s of {recording}, whose timestamps from there on "
                "occur again after its first join"
            )
            then = "from there on"
        else:
            where = f"it reaches the first join of {recording} (at {self.from_s:.2f} s)"
            then = "from that join on"
        jsonout.log_warn(
            "clip_after_join_refused",
            f"{left or f'Refused {name}'}: {where}, and no correct stream copy of that "
            f"recording could be made ({self.why}), so "
            + (
                "it was not re-exported: run again once the copy can be made"
                if left
                else f"nothing {then} is exported until the copy can be made"
            ),
            [source],
            logger=log,
        )


def all_refused(refused: dict[str, str]) -> ValueError:
    """The error of a run whose every clip was refused (``{clip name: its source}``)."""
    names = sorted({source_path(s).name for s in refused.values()})
    return ValueError(
        f"No clip could be exported: all {len(refused)} clip(s) reach the first join of a "
        f"recording that got no correct stream copy ({', '.join(names)}; see the "
        "clip_after_join_refused warnings). Pick clips before the join, or run again once the "
        "copy can be made"
    )


def refusal(src: Path) -> Refusal | None:
    """The refusal saved with the verdict of the recording ``src`` (recorded path) when its
    stream copy could not be made, read without trying a copy; None when it needs no copy, has
    one or was never judged. One whose first join is not known refuses every clip. A later run
    tries the copy again (:func:`ensure_copy`, once per process); a copy it makes lifts it."""
    try:
        folder = cache.source_folder(src)
        if (held := _REFUSED.get(str(folder))) is not None:
            return held
        stored = cache.load_json(folder / TIMELINE_FILE)
    except OSError:
        return None
    verdict = Verdict.from_json(stored)
    if verdict is None or not verdict.remux or not isinstance(stored, dict):
        return None
    entry = stored.get(REFUSED)  # a copy made writes the verdict without it
    if not isinstance(entry, dict):
        return None
    at, why = entry.get("from_s"), entry.get("why")
    why = why if isinstance(why, str) else ""
    if isinstance(at, bool) or not isinstance(at, (int, float)):
        return Refusal(0.0, why, known=False)  # where the join is was not read: all of it
    return Refusal(float(at), why, repeats=entry.get("repeats") is True)


def refused_from(src: Path) -> float | None:
    """The time (s) from which the clips of ``src`` are refused (:func:`refusal`), or None."""
    found = refusal(src)
    return None if found is None else found.from_s


def first_join(cdir: Path, io: Path) -> tuple[float, bool] | None:
    """``(from where the clips of the recording read at io are refused, whether a time before
    its first join occurs again)`` (s, from the file's start as its clips count,
    :attr:`~cutpoint.ffmpeg_utils.MediaInfo.fstart`), from its timing map in ``cdir``: the
    earliest first jump of its streams, or the earliest time a later jump lands on below it
    (a jump back: a seek to a time from there can land after the join). None without the map,
    a jump in it or a probe."""
    known = timing.TimingMap.from_json(cache.load_json(cdir / timing.MAP_FILE))
    streams = known.streams if known is not None else ()
    joins = [s.jumps[0].before for s in streams if s.jumps]
    if not joins:
        return None
    join = min(joins)
    again = [j.after for s in streams for j in s.jumps if j.after < join]
    try:
        with stage.unrepaired():
            info = probe(io)
    except (FFmpegError, OSError):
        return None
    return max(0.0, min([join, *again]) - info.fstart), bool(again)


def scanned(info: MediaInfo) -> bool:
    """Whether a source with probe ``info`` is checked for timestamp jumps (MPEG-TS, MPEG-PS)."""
    return info.container.split(",")[0] in CONTAINERS


def check(src: Path, info: MediaInfo | None = None) -> Verdict | None:
    """The verdict for ``src`` (cached in its cache folder), or None when it is not checked:
    a container other than MPEG-TS/PS, or a file neither PyAV nor ffmpeg can read.

    A source whose timestamps jump by :data:`JUMPED_S` or more in all (the jumps of a stream
    added up, back negative) gets a copy, whatever its probed length: a jump can leave that right
    by chance. So does one whose clock jumps and later returns, when it runs :data:`JUMPED_S` or
    more off for :data:`HELD_S` or longer in between (#1978). Damaged timestamps that jump away
    and back at once cancel out, as ffmpeg's corrections of them do; a stream that only starts
    late or ends early does not jump.

    ``info``: the probe of the recording itself (not of its copy); probed when None.
    """
    found = Verdict.from_json(cache.load_json(cache.source_dir(src, create=False) / TIMELINE_FILE))
    if found is not None:
        return found
    io = remap_source(src)
    with stage.unrepaired():
        if info is None:
            info = probe(io)
        if not scanned(info):
            return None
        try:
            streams = timing.read(src)
        except FFmpegError as err:
            return _check_log(src, io, info, err)
    jumps = max(
        (s.jumps for s in streams.streams),
        key=lambda js: (abs(sum(j.size for j in js)), len(js)),
        default=(),
    )
    remux = any(abs(s.jumped) >= JUMPED_S or _held_off(s) for s in streams.streams)
    net = sum(j.size for j in jumps)
    back = net < 0 if abs(net) >= JUMPED_S or not jumps else jumps[0].size < 0
    verdict = Verdict(len(jumps), info.duration, streams.plays_s, remux, back)
    cache.save_json(cache.source_dir(src) / TIMELINE_FILE, verdict.to_json())
    return verdict


def _held_off(stream: timing.StreamTiming) -> bool:
    """Whether ``stream`` runs :data:`JUMPED_S` or more off its first clock for :data:`HELD_S` or
    longer between its jumps (or after its last): a clock that jumps and later returns."""
    off = 0.0
    for i, jump in enumerate(stream.jumps):
        off += jump.size
        until = stream.jumps[i + 1].before if i + 1 < len(stream.jumps) else stream.end
        if abs(off) >= JUMPED_S and until - jump.after >= HELD_S:
            return True
    return False


def _check_log(src: Path, io: Path, info: MediaInfo, why: FFmpegError) -> Verdict | None:
    """:func:`check` without a timing map (``why``): from the jumps the installed ffmpeg logs in
    a stream copy of the recording. Not cached, so the next run reads the map again. None when
    ffmpeg cannot read the file either."""
    logger.warning("%s: %s; looking for timestamp jumps with ffmpeg instead", src.name, why)
    audio = ["-map", "0:a:0"] if info.audio_streams else []
    args = ["ffmpeg", "-nostdin", "-v", "warning", "-i", str(io), "-map", "0:V:0?", *audio,
            "-c", "copy", "-f", "null", "-"]  # fmt: skip
    try:
        res = run_progress(args, info.duration, f"timestamp check {src.name}")
    except FFmpegError as err:
        logger.warning(
            "%s: timestamp check failed (%s); read as it is, so footage after a jump in its "
            "timestamps may be left out",
            src.name,
            err,
        )
        return None
    jumps = [int(us) / 1e6 for us in _DISCONTINUITY.findall(res.stderr)]
    # the net jump: ffmpeg logs a pause of one stream as a jump ahead and one back. A clock
    # that jumps and later returns (HELD_S, #1978) is not seen here: the log gives the jumps'
    # sizes, not where they are
    net = sum(jumps)
    return Verdict(len(jumps), info.duration, info.duration - net, abs(net) >= JUMPED_S, net < 0)


def _drop_stale_caches(cdir: Path) -> None:
    """Remove what a source's cache folder holds from reads of the recording cut short at the
    probed length (scene cuts, read errors, events, OCR, vision, category), when a copy is made
    after reads of the recording itself; the audio, loudness and transcripts are kept. The
    sound files (made from the recording, not the copy) go holding their lock, without waiting:
    while another run holds it they stay, and no longer count once the copy is there
    (:func:`cutpoint.sound.load` compares what was read)."""
    sound_dir = cdir / sound.FOLDER
    lock = folders.lock_path(sound_dir)
    for entry in cdir.iterdir():
        if any(entry.match(pattern) for pattern in _KEPT):
            continue
        if entry == sound_dir or (lock is not None and entry.name == lock.name):
            continue  # below, under the lock
        try:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except OSError as err:
            logger.debug("could not remove stale cache %s: %s", entry, err)
    if not sound_dir.is_dir():
        return
    try:
        with folders.swap_lock(sound_dir):
            (sound_dir / sound.SIDECAR).unlink(missing_ok=True)  # first: no half folder counts
            shutil.rmtree(sound_dir)
    except FolderBusyError:
        logger.debug("sound files %s in use by another run; left as they are", sound_dir)
    except OSError as err:
        logger.debug("could not remove stale cache %s: %s", sound_dir, err)


def copy_kind(src: Path, info: MediaInfo | None = None) -> CopyKind:
    """The kind a new stream copy of ``src`` is made as (a copy already made keeps its own,
    :func:`find_copy`): an MPEG-PS (ffprobe's container ``mpeg``: ``.mpg``, ``.vob``) whose
    picture and every sound track the ``mpeg`` muxer writes (:data:`PS_VIDEO`,
    :data:`PS_AUDIO`) as a program stream, whose muxer takes a picture without a timestamp, as
    Matroska's does not (#2197). Any other source as Matroska, as before.

    ``info``: the probe of the recording itself; probed when None."""
    if info is None:
        with stage.unrepaired():
            info = probe(remap_source(src))
    if info.container.split(",")[0] != PROGRAM_STREAM.muxer or info.vcodec not in PS_VIDEO:
        return MATROSKA
    codecs = [info.acodec] if info.audio_streams else []
    if info.audio_streams > 1:  # the probe names the first track's codec only
        with stage.unrepaired():
            streams = ffprobe_json(info.path, show_streams=True).get("streams", [])
        codecs = [s.get("codec_name") for s in streams if s.get("codec_type") == "audio"]
    return PROGRAM_STREAM if all(c in PS_AUDIO for c in codecs) else MATROSKA


def find_copy(cdir: Path, size: int | None = None) -> Path | None:
    """The stream copy in the cache folder ``cdir``: the first file of :data:`COPY_KINDS` there
    (a Matroska copy first) of ``size`` bytes (any size when None), or None."""
    for kind in COPY_KINDS:
        copy = cdir / kind.file
        with contextlib.suppress(OSError):
            if copy.is_file() and (size is None or copy.stat().st_size == size):
                return copy
    return None


def ensure_copy(src: Path, verdict: Verdict) -> Path | None:
    """The stream copy of ``src`` on ffmpeg's clock, remuxed into its cache folder when it is
    missing; None when it cannot be made (too little free space, ffmpeg failed: a WARNING and
    the ``--json`` warning ``timeline_remux_failed``; not tried again in this process).

    One run at a time makes the copy of a source (a lock in its cache folder); another waits
    and uses the copy that run made.
    """
    io = remap_source(src)
    st = io.stat()
    cdir = cache.source_dir(src)
    key = stage.stage_key(io)
    if key in _FAILED:
        if not jsonout.has_warning("timeline_remux_failed", [src]):
            jsonout.warn("timeline_remux_failed", _FAILED[key], [src])
        return None
    if (copy := _registered(key, cdir, st)) is not None:
        if any((cdir / k.file).exists() for k in COPY_KINDS if k.file != copy.name):
            with contextlib.suppress(FolderBusyError), folders.swap_lock(cdir / "timeline"):
                _drop_other_copies(cdir, copy)  # one an earlier run could not remove
        return copy
    with _copy_lock(cdir, src):
        return _make_copy(src, verdict, io, st, cdir, key)


def _drop_other_copies(cdir: Path, copy: Path) -> None:
    """Remove the copies of ``cdir`` of another kind than ``copy`` (else a kind looked for
    first would be read once the index lost ``copy``), holding the copy's lock; one that cannot
    be removed (open in another program) is left for a later run."""
    for other in COPY_KINDS:
        if other.file != copy.name:
            try:
                (cdir / other.file).unlink(missing_ok=True)
            except OSError as err:
                logger.debug("could not remove %s: %s", cdir / other.file, err)


COPY_WAIT_S = 3600.0  # how long to wait for another run's stream copy before giving up


@contextlib.contextmanager
def _copy_lock(cdir: Path, src: Path) -> Iterator[None]:
    """Hold the lock of the copy in ``cdir`` (:func:`cutpoint.folders.swap_lock`), waiting for
    another run that holds it (a stale one is taken over)."""
    held = ExitStack()
    waiting = False
    deadline = time.monotonic() + COPY_WAIT_S
    while True:
        try:
            held.enter_context(folders.swap_lock(cdir / "timeline"))
            break
        except FolderBusyError:
            if time.monotonic() >= deadline:
                raise  # its text says how to clear the lock
            if not waiting:
                waiting = True
                logger.info("%s: waiting for another run to finish its stream copy", src.name)
            time.sleep(0.2)
    with held:
        yield


def _make_copy(
    src: Path, verdict: Verdict, io: Path, st: os.stat_result, cdir: Path, key: str
) -> Path | None:
    """:func:`ensure_copy` holding the copy's lock: the copy another run made while this one
    waited is used, else it is remuxed (:func:`copy_kind`; a program stream whose copy fails is
    remuxed once more as Matroska) and checked (:func:`copy_fault`). The new copy replaces any
    of another kind in ``cdir``."""
    if (copy := _registered(key, cdir, st)) is not None:
        return copy
    stored = cache.load_json(cdir / TIMELINE_FILE) or {}
    size = stored.get("copy_size")
    copy = find_copy(cdir, size) if isinstance(size, int) else None
    if copy is not None:
        _register(key, copy, st)  # the index lost it (another run wrote it meanwhile)
        return copy
    _clean_parts(cdir)
    free = shutil.disk_usage(cdir).free
    if free < FREE_FACTOR * st.st_size:
        _failed(
            src,
            verdict,
            f"too little free space in {cdir.parent} ({_size(free)} free, "
            f"{_size(round(FREE_FACTOR * st.st_size))} needed)",
            key,
        )
        return None
    try:
        with stage.unrepaired():
            info = probe(io)
        kind = copy_kind(src, info)  # probes again a program stream with two sound tracks or more
    except FFmpegError as err:
        _failed(src, verdict, f"ffprobe failed: {err}", key)
        return None
    logger.info("%s: remuxing a stream copy (%s) into the cache", src.name, _size(st.st_size))
    part = _part(cdir, kind)
    first = ""  # the fault of the copy a fallback was made for: the WARNING names both
    try:
        while True:
            try:
                _remux(src, io, part, kind, verdict)
                why = copy_fault(part, verdict, info, cdir / timing.MAP_FILE, io)
                fault = why and f"the copy was wrong: {why}"
            except FFmpegError as err:
                if kind not in _FALLBACK:
                    raise
                fault = f"ffmpeg failed: {err}"
            if not fault:
                break
            with contextlib.suppress(OSError):  # still locked: a later run removes it
                part.unlink(missing_ok=True)
            if (fallback := _FALLBACK.get(kind)) is None:
                _failed(src, verdict, _then(first, kind, fault), key)
                return None
            logger.info("%s: no %s stream copy (%s); remuxing it as %s", src.name,
                        kind.muxer, fault, fallback.muxer)  # fmt: skip
            first = fault
            kind = fallback
            part = _part(cdir, kind)
        copy = cdir / kind.file
        # os.replace, not Path.replace: tests patch cache.os.replace
        cache.retry_locked(partial(os.replace, part, copy), copy, "replace")
    except FFmpegError as err:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        _failed(src, verdict, _then(first, kind, f"ffmpeg failed: {err}"), key)
        return None
    except BaseException:
        with contextlib.suppress(OSError):  # still locked (Windows, right after Ctrl+C)
            part.unlink(missing_ok=True)
        raise
    _drop_other_copies(cdir, copy)
    if "copy_size" not in stored:  # the reads so far were of the recording, cut short
        _drop_stale_caches(cdir)
    size = copy.stat().st_size
    cache.save_json(cdir / TIMELINE_FILE, {**verdict.to_json(), "copy_size": size})
    _REFUSED.pop(str(cdir), None)  # a copy made lifts a refusal of this run
    _register(key, copy, st)
    return copy


def _then(first: str, kind: CopyKind, fault: str) -> str:
    """Why no copy was made: ``fault``, the fault of the copy as ``kind``, after ``first``, the
    fault of the copy that ``kind`` was the fallback of ("" when there was none)."""
    return f"{first}; as {kind.muxer}: {fault}" if first else fault


def _part(cdir: Path, kind: CopyKind) -> Path:
    """A name in ``cdir`` for a copy as ``kind`` while it is written, of this run alone."""
    return cdir / f"timeline.{os.getpid()}.{uuid.uuid4().hex[:8]}.part.{kind.ext}"


def _remux(src: Path, io: Path, part: Path, kind: CopyKind, verdict: Verdict) -> None:
    """Remux the recording ``src`` (read at ``io``) into ``part`` as ``kind``, on ffmpeg's clock.
    Not ``-fflags +genpts``: at a join ahead it stamps the last reference picture before it with
    the time of a picture after it (#2197).

    Raises:
        FFmpegError: When ffmpeg fails (``part`` may be left)."""
    args = ["ffmpeg", "-nostdin", "-y", "-v", "warning", "-i", str(io), "-map", "0:V",
            "-map", "0:a?", "-c", "copy", "-ignore_unknown", "-f", kind.muxer, str(part)]  # fmt: skip
    with stage.unrepaired():
        run_progress(args, verdict.read_s, f"timeline remux {src.name}")


def copy_fault(copy: Path, verdict: Verdict, info: MediaInfo, map_file: Path, source: Path) -> str:
    """Why the stream copy ``copy`` of a recording (its ``verdict``, its probe ``info``, the
    file of its timing map and the recording itself, ``source``) is wrong, "" when it is not
    (:func:`packets_fault`, with :func:`copy_slack` and :func:`reorder_limit`): one pass over the
    packets of the copy, and of the recording's pictures, with PyAV, nothing decoded. Without
    the map (the recording's packets could not be read) its length and its streams are not
    checked; a copy, or recording, PyAV cannot read is not checked at all (a WARNING), as before
    the check."""
    import av  # noqa: PLC0415 - loads the ffmpeg libraries
    from av.error import FFmpegError as AVError  # noqa: PLC0415

    known = timing.TimingMap.from_json(cache.load_json(map_file))
    plays = None if known is None else verdict.read_s
    fps = float(info.fps)
    slack = copy_slack(known, verdict.discontinuities, fps)
    try:
        with stage.unrepaired(), av.open(str(source)) as media:
            reorder = reorder_limit(source_reorder(media), fps)
        with av.open(str(copy)) as media:
            return packets_fault(timing.walk(media), plays, slack, reorder, known)
    except (AVError, OSError) as err:
        logger.warning(
            "%s: the stream copy or its recording could not be read for its check (%s); the "
            "copy is used",
            copy,
            err,
        )
        return ""


def source_reorder(media: Any) -> float:
    """How long (s) at most the recording ``media`` (opened with PyAV) shows a picture after it
    is decoded: its reorder delay, as a stream copy keeps it. A picture shown over
    :data:`cutpoint.timing.AHEAD_S` after it is decoded is not counted: it was stamped from
    elsewhere (from across a join, #2198), as the timing map takes it."""
    late = 0.0
    for packet in media.demux(video=0):
        if packet.pts is None or packet.dts is None:
            continue
        shown = (packet.pts - packet.dts) * float(packet.time_base)
        if shown <= timing.AHEAD_S:
            late = max(late, shown)
    return late


def reorder_limit(source: float, fps: float | None) -> float:
    """How long (s) after it is decoded a picture of a copy at ``fps`` may be shown: as long as
    in the recording (``source``, :func:`source_reorder`) and a frame (a Matroska copy rounds to
    the millisecond), at least :data:`~cutpoint.ffmpeg_utils.KEY_REORDER_S` and at most
    :data:`cutpoint.timing.AHEAD_S`; the frame is left out when the rate is not known."""
    frame = 1 / fps if fps and fps > 0 else 0.0
    return min(timing.AHEAD_S, max(KEY_REORDER_S, source + frame))


def copy_slack(known: timing.TimingMap | None, joins: int, fps: float) -> float:
    """How much longer (s) than the recording plays its stream copy may be: ``joins`` + 2
    frames at ``fps``, and at each join how far the jumps of the streams of the timing map
    ``known`` differ: ffmpeg moves every stream by the jump of the first one that reaches the
    join, so another one keeps a gap that long there (98 ms in a real join)."""
    slack = (joins + 2) / fps
    jumping = [s.jumps for s in known.streams if s.jumps] if known is not None else []
    for i in range(max(map(len, jumping), default=0)):
        sizes = [js[i].size for js in jumping if i < len(js)]
        slack += max(sizes) - min(sizes)
    return slack


_KINDS = {"video": ("picture stream", "picture streams"), "audio": ("sound track", "sound tracks")}


def _count(n: int, kind: str) -> str:
    return f"{n} {_KINDS[kind][n != 1]}"


def packets_fault(
    packets: Generator[tuple[Any, float], None, timing.TimingMap],
    plays: float | None,
    slack: float,
    reorder: float = KEY_REORDER_S,
    known: timing.TimingMap | None = None,
) -> str:
    """Why the stream copy whose packets :func:`cutpoint.timing.walk` gives is wrong, or "":

    - a picture with both timestamps is shown before it is decoded, or over ``reorder`` (s)
      after (:func:`reorder_limit`: stamped with the time of another picture, as ``-fflags
      +genpts`` stamps one at a join ahead: by the size of the jump);
    - its timestamps still jump (:mod:`cutpoint.timing`);
    - it has fewer picture streams or sound tracks with packets than the recording's timing map
      ``known`` (a muxer that wrote a stream as another kind, or as data, and exited 0);
    - it plays (from its first time to its last, of every stream) more than ``slack`` (s)
      longer than ``plays``, the recording with its jumps taken out (None: not checked). It may
      be shorter: ffmpeg leaves out the pictures before the first key frame."""
    while True:
        try:
            packet, _ = next(packets)
        except StopIteration as done:
            found: timing.TimingMap = done.value
            break
        if packet.stream.type != "video" or packet.pts is None or packet.dts is None:
            continue
        base = float(packet.time_base)
        late = (packet.pts - packet.dts) * base
        if not 0 <= late <= reorder:
            return (
                f"a picture decoded at {packet.dts * base:.3f} s is shown at "
                f"{packet.pts * base:.3f} s"
            )
    if jumped := next((s for s in found.streams if s.jumps), None):
        return f"its timestamps still jump at {jumped.jumps[0].before:.3f} s"
    for kind in _KINDS:
        want = sum(s.kind == kind for s in known.streams) if known is not None else 0
        got = sum(s.kind == kind for s in found.streams)
        if got < want:
            return f"the copy has {_count(got, kind)}, the recording {want}"
    if plays is None or not found.streams:
        return ""
    length = max(s.end for s in found.streams) - min(s.start for s in found.streams)
    if length > plays + slack:
        return f"it plays {length:.3f} s, the recording {plays:.3f} s"
    return ""


def _registered(key: str, cdir: Path, st: os.stat_result) -> Path | None:
    """The copy in ``cdir`` (a file of :data:`COPY_KINDS`) the timeline index lists for the
    source ``key`` as it is now, or None."""
    entry = stage.timeline_index().get(key)
    if not isinstance(entry, dict):
        return None
    try:
        listed = Path(cache.cache_root() / entry["file"])
        copy = next((cdir / k.file for k in COPY_KINDS if listed == cdir / k.file), None)
        if (
            copy is not None
            and entry["size"] == st.st_size
            and entry["mtime_ns"] == st.st_mtime_ns
            and copy.stat().st_size == entry["copy_size"]
        ):
            return copy
    except (OSError, KeyError, TypeError):
        pass
    return None


def _register(key: str, copy: Path, st: os.stat_result) -> None:
    """List ``copy`` in the timeline index for the source ``key``."""
    root = cache.cache_root()
    path = root / stage.TIMELINE_INDEX
    entry = {
        "file": copy.relative_to(root).as_posix(),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "copy_size": copy.stat().st_size,
    }
    try:
        with stage.index_lock(path):  # read under the lock: another run may have added entries
            data = cache.load_json(path)
            index = data if isinstance(data, dict) else {}
            index[key] = entry
            cache.save_json(path, index)
    except FolderBusyError as err:
        logger.warning(
            "%s: timeline index not updated (%s); the copy is read from its cache folder",
            key,
            err,
        )


def _clean_parts(cdir: Path) -> None:
    """Remove the ``.part`` copies of runs that are gone (a hard-killed run leaves its own)."""
    for kind in COPY_KINDS:
        for part in cdir.glob(kind.part_glob):
            m = _PART.fullmatch(part.name)
            try:
                if m and procs.pid_alive(int(m.group(1)), part.stat().st_mtime):
                    continue
                part.unlink()
            except OSError as err:
                logger.debug("could not remove %s: %s", part, err)


def _size(n: int) -> str:
    """``5.6 GB``, or ``120 MB`` below 1 GB."""
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def _jumps(verdict: Verdict) -> str:
    """``its recordings' timestamps jump back at 1 join (the file says 12.0 s, it plays
    24.0 s)``."""
    way = "back" if verdict.back else "ahead"
    joins = "join" if verdict.discontinuities == 1 else "joins"
    return (
        f"its recordings' timestamps jump {way} at {verdict.discontinuities} {joins} "
        f"(the file says {verdict.probed_s:.1f} s, it plays {verdict.read_s:.1f} s)"
    )


def _failed(src: Path, verdict: Verdict, why: str, key: str) -> None:
    """Warn that no copy of ``src`` could be made (``why``) and save, with its verdict, from
    where its clips are refused (:func:`refusal`); the next run tries the copy again."""
    cdir = cache.source_dir(src)
    found = first_join(cdir, remap_source(src))
    at, repeats = found if found is not None else (None, False)
    then = "the footage after the first join may be left out or wrong, and "
    if at is None:
        then += "where that join is could not be read, so no clip of it is exported"
    elif repeats and at <= 0:
        then += (
            "its timestamps start over at that join, so no place in it can be found reliably "
            "and no clip of it is exported"
        )
    elif repeats:
        then += (
            f"its timestamps from {at:.2f} s on occur again after that join, so no clip that "
            f"reaches {at:.2f} s is exported"
        )
    else:
        then += f"no clip that reaches that join (at {at:.2f} s) is exported"
    message = (
        f"{src.name}: {_jumps(verdict)}, but no stream copy could be made ({why}); it is "
        f"read as it is, so {then}"
    )
    logger.warning("%s", message)
    _FAILED[key] = message
    short = why.splitlines()[0] if why else ""
    if len(short) > WHY_CHARS:
        short = short[: WHY_CHARS - 3] + "..."
    refused = {"from_s": None if at is None else round(at, 6), "why": short, "repeats": repeats}
    # kept for this run too: a save that fails (a full disk) must not let its clips through
    _REFUSED[str(cdir)] = (
        Refusal(0.0, short, known=False)
        if at is None
        else Refusal(refused["from_s"], short, repeats=repeats)
    )
    # read as it is from here: the next copy drops what these reads cache (no copy_size)
    with contextlib.suppress(OSError):
        cache.save_json(cdir / TIMELINE_FILE, {**verdict.to_json(), REFUSED: refused})
    if not jsonout.has_warning("timeline_remux_failed", [src]):
        jsonout.warn("timeline_remux_failed", message, [src])


def _no_copy(src: Path, why: str, then: str = "re-run once the copy can be made") -> FFmpegError:
    """The error for a source whose recorded times are on its stream copy's timeline, read
    without the copy."""
    return FFmpegError(
        f"{src.name}: its times are on the timeline of its stream copy, but {why}; {then}"
    )


def remuxed_sources(highlights: Any) -> list[str]:
    """The sources a project's analysis read through their stream copy: the ``path`` of each
    highlights.json ``sources`` entry with a ``timeline`` record (none when ``highlights`` is
    not a highlights.json dict), for :func:`prepare_sources` ``required``."""
    entries = highlights.get("sources") if isinstance(highlights, dict) else None
    return [
        e["path"]
        for e in entries or []
        if isinstance(e, dict) and e.get("timeline") and isinstance(e.get("path"), str)
    ]


def prepare_sources(
    sources: Iterable[Path], *, required: Collection[str] = ()
) -> dict[str, dict[str, Any]]:
    """Check every source and make the stream copies the ones with timestamp jumps need.

    Returns:
        The highlights.json ``timeline`` entry (:meth:`Verdict.record`) by source path, for
        the sources read through a copy.

    Raises:
        FFmpegError: When a source in ``required`` (paths whose recorded times are on the
            copy's clock, such as a project's remuxed sources) gets no copy (its check failed,
            finds no jumps or the copy could not be made): read in place, its times would
            point elsewhere. A missing file is left to the caller's read.
    """
    out: dict[str, dict[str, Any]] = {}
    needed = {stage.stage_key(p) for p in required}
    for src in dict.fromkeys(sources):
        need = stage.stage_key(src) in needed
        try:
            verdict = check(src)
        except (OSError, FFmpegError) as err:  # missing or unreadable: the caller's read says so
            if need and remap_source(src).exists():
                raise _no_copy(src, f"its timestamp check failed: {err}") from err
            logger.debug("%s: timestamp check skipped (%s)", src, err)
            continue
        if verdict is None or not verdict.remux:
            if need:
                why = (
                    "its timestamp check gave no verdict"
                    if verdict is None
                    else "no jumps were found"
                )
                raise _no_copy(src, f"{why} this time", "analyze the project again")
            continue
        copy = ensure_copy(src, verdict)
        if copy is None:
            if need:
                raise _no_copy(src, "it could not be made (see the WARNING above)")
            continue  # read as it is from here (_failed saved the verdict so)
        out[str(src)] = verdict.record()
        size = copy.stat().st_size
        message = (
            f"{src.name}: {_jumps(verdict)}; reading a stream copy remuxed into the cache "
            f"({_size(size)})"
        )
        seen = (stage.stage_key(src), size)
        if seen not in _REPORTED:
            _REPORTED.add(seen)
            logger.info("%s", message)
        if not jsonout.has_warning("timeline_remuxed", [src]):
            jsonout.warn("timeline_remuxed", message, [src])
    return out
