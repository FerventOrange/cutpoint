"""``cutpoint assemble``: join the clips currently in a folder into one video.

Order comes from the filenames (natural sort), never from manifest.json, so the
user can delete/rename/reorder clips after reviewing them.

Audio edge fades: ``cutpoint clips`` and ``cutpoint extend`` bake a short audio fade
in/out into every clip (manifest ``audio_fade``), so the clips, the Resolve
timeline and final.mp4 all sound the same. ``assemble`` only adds the fade
(``audio_fade``, default 0.25 s) to clips that do not carry one: files added by
hand. Clips are never faded twice. The video stays
a hard cut unless ``transition="fade"``.

Audio transitions (``audio_transition``) follow the video by default: ``cut`` with cuts,
``crossfade`` with fades. A fade can also take hard audio cuts (:func:`crossfade`), which get
the edge fades as on cuts. A cut cannot take an audio crossfade: the clips have no audio past
their ends to overlap without moving the later clips' audio off their video.

Joins (``joins``, :func:`read_joins`): a list of clip pairs that sets single joins to ``cut`` or
``fade``; ``transition`` stays the default of the others. The audio follows each join's video: a
Cut join is an audio cut, a Fade join takes ``audio_transition`` (a crossfade under
``transition="cut"``, which has no audio transition of its own to give). There is one fade length.
Joins that all come out the same take the plain cut or fade join. Mixed joins follow the video,
as crossfades do (:func:`clip_offsets`).

Exact clips (manifest ``exact``: a word splice of the AI Chat, cut at its own edges) are joined
with hard cuts whatever ``transition`` or ``joins`` say (:func:`hard_cuts`), and get at most
:data:`cutpoint.planning.EXACT_AUDIO_FADE_S` of edge fade, so a short word keeps its sound.

Peak compression (``compress_peaks``, see :data:`cutpoint.encode.PEAK_PRESETS`) works the
same way: clips exported with it (manifest ``compress_peaks``) are left alone, the others
are measured and get the compressor and leveling gain in the join, before the edge fade.

Output format (``output_format``, :data:`OUTPUT_FORMATS`): ``mp4`` joins the clips into
final.mp4; ``fcpxml`` or ``otio`` writes only that timeline, referencing the clips, without
joining or encoding anything. final.srt is written either way.

:func:`assemble_project` assembles the moments of a project without keeping clips: they are
exported into a temporary folder in the project (:func:`temporary_clips`), removed afterwards.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import shutil
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from itertools import pairwise
from pathlib import Path, PurePath

from cutpoint import cache, ffmpeg_utils, folders, jsonout, paths, srt, written
from cutpoint.clips import ExportOptions, Selection, export_clips
from cutpoint.config import AUDIO_TRANSITIONS, OUTPUT_FORMATS, get_config
from cutpoint.encode import (
    A_FMT,
    AUDIO_OUT,
    BT709_TAGS,
    PEAK_PRESETS,
    PEAK_TAG,
    SILENCE,
    TAG_BT709,
    audio_fade_filter,
    bt601_matrix,
    bt709_filter,
    color_kind,
    filter_path,
    limiter_chain,
    plan_set,
)
from cutpoint.errors import FFmpegError, FolderBusyError
from cutpoint.ffmpeg_utils import (
    CAP_FACTOR,
    CAP_MIN_S,
    INPUT_PROTOCOLS,
    FFmpegStalled,
    MediaInfo,
    VideoEncoder,
    Watch,
    clip_momentary,
    encode_with_fallback,
    ffprobe_json,
    filter_script_args,
    has_soxr,
    measure_loudness,
    probe,
    run,
)
from cutpoint.planning import EXACT_AUDIO_FADE_S, manifest_entries
from cutpoint.projectfiles import FINAL_VERTICAL, FINAL_VIDEO
from cutpoint.segments import MAX_SEGMENTS
from cutpoint.timeline import clip_offsets, per_join, write_timeline
from cutpoint.utils import clip_files

logger = logging.getLogger(__name__)


def list_clips(clips_dir: Path, exclude: set[Path]) -> list[Path]:
    """All .mp4 files directly in ``clips_dir`` in natural filename order."""
    return [p for p in clip_files(clips_dir) if p.resolve() not in exclude]


def baked_fades(clips_dir: Path, files: list[Path]) -> list[float]:
    """Audio fade already baked into each file, per its folder's manifest.json entry (renamed
    clips included, see :func:`~cutpoint.planning.manifest_entries`; 0 if none)."""
    by_file = manifest_entries(clips_dir, files)
    return [float((by_file.get(f.name) or {}).get("audio_fade") or 0.0) for f in files]


def _peak_tagged(path: Path) -> bool:
    """Whether ``path`` carries :data:`~cutpoint.encode.PEAK_TAG` (its container comment)."""
    try:
        comment = run(["ffprobe", "-v", "error", "-show_entries", "format_tags=comment",
                       "-of", "default=nw=1:nk=1", "-i", str(path)])  # fmt: skip
    except FFmpegError:
        return False
    return PEAK_TAG in comment


def baked_peaks(clips_dir: Path, files: list[Path]) -> list[bool]:
    """Whether each file already has peak compression baked in: its folder's manifest entry
    (renamed clips included, see :func:`~cutpoint.planning.manifest_entries`) says so, or, for a
    file without one (added during review), its own tag. The entry wins: ffmpeg copies a
    tagged source's comment into a clip exported without it."""
    by_file = manifest_entries(clips_dir, files)
    return [
        e.get("compress_peaks") in PEAK_PRESETS
        if (e := by_file.get(f.name)) is not None
        else _peak_tagged(f)
        for f in files
    ]


def peak_filters(
    clips_dir: Path, files: list[Path], infos: list[MediaInfo], preset: str
) -> list[str]:
    """Per-clip :meth:`~cutpoint.encode.PeakPlan.filter` for ``preset`` (all "" for ``off``).

    Clips with compression baked in (:func:`baked_peaks`) count for the typical level and
    the mean loudness but get no filter and no makeup. Track 0 is measured, as
    :func:`_audio_chain` uses; the clips that get a filter again through their gain and
    compressor for the makeup (:func:`~cutpoint.encode.plan_makeup`).
    """
    if preset == "off":
        return [""] * len(files)
    baked = baked_peaks(clips_dir, files)
    if all(baked):
        logger.info("Compress peaks: every clip is already compressed (baked)")
        return [""] * len(files)
    final = _FINAL.get()  # plan_set's worker threads do not inherit the context: hand it over
    plan = plan_set(
        preset,
        lambda n, chain: _measure_watched(
            lambda watch: clip_momentary(
                files[n], min(infos[n].audio_streams, 1), chain=chain, watch=watch
            ),
            files[n],
            infos[n].duration,
            final,
        ),
        [i.duration for i in infos],
        [not b for b in baked],
        sum(baked),
    )
    if plan is None:
        return [""] * len(files)
    return [plan.filter(i) for i in range(len(files))]


def _movie(info: MediaInfo, stream: str) -> str:
    """The source filter, and ",", that starts a chain with the first ``stream`` (``V``:
    video, ``a``: audio) of ``info``'s clip, as ``[<i>:V:0]`` or ``[<i>:a:0]`` would. A join
    reads its clips inside the filter graph, not with an ``-i`` each, so its command line stays
    short however many clips it joins (#1480). Local files only, as for ``-i``
    (:data:`~cutpoint.ffmpeg_utils.INPUT_PROTOCOLS`)."""
    name = "movie" if stream == "V" else "amovie"
    # escaped as in filter_path: ":" for the option value, "," for the graph
    protocols = INPUT_PROTOCOLS.replace(",", "\\,")
    return (
        f"{name}={filter_path(info.path.resolve())}:s={stream}\\\\:0"
        f":format_opts=protocol_whitelist={protocols},"
    )


# The filters that turn a clip's frames upright, as ffmpeg turns an -i input's; a movie source's
# frames come as stored. The key is MediaInfo.rotation, counter-clockwise like ffprobe's display
# matrix, and the frame is turned that way: 90 is cclock, and a phone's portrait clip, -90 in
# ffprobe, is 270 and clock. MIRRORED is for a matrix that also mirrors (MediaInfo.mirrored): the
# same angle then takes other filters, those ffmpeg picks for an -i input (#1936). The frames keep
# the display matrix, which ffmpeg 7.1 writes to the output, so a player would turn the joined
# video again (#1881): UNTAG drops it.
UPRIGHT = {90: "transpose=cclock,", 180: "hflip,vflip,", 270: "transpose=clock,"}
MIRRORED = {
    0: "vflip,",
    90: "transpose=clock_flip,",
    180: "hflip,",
    270: "transpose=cclock_flip,",
}
UNTAG = "sidedata=mode=delete:type=DISPLAYMATRIX,"


def _audio_chain(
    i: int,
    info: MediaInfo,
    fade: float,
    peaks: str = "",
    end: float | None = None,
) -> str:
    """``[a<i>]`` from ``info``'s clip (:func:`_movie`): common format, ``peaks``
    (:func:`peak_filters`), edge fade, then padded/trimmed to ``end`` s if given.

    Only track 0 is used; a multi-track input whose track 0 is shorter than its longest
    track (``audio_duration``) keeps the old fade-out, after track 0 ends.
    """
    if info.audio_streams:
        return (
            f"{_movie(info, 'a')}asetpts=PTS-STARTPTS,{A_FMT}{peaks}"
            f"{audio_fade_filter(info.duration, fade, info.audio_duration)}"
            f"{'' if end is None else f',apad,atrim=end={end:.6f}'}[a{i}]"
        )
    return f"{SILENCE},atrim=duration={info.vduration:.3f}[a{i}]"


def _normalize_inputs(
    infos: list[MediaInfo],
    fades: list[float] | None = None,
    peaks: list[str] | None = None,
    ends: list[float] | None = None,
) -> tuple[list[str], Fraction]:
    """Per-input filter chains producing [v<i>]/[a<i>] with identical params, the audio
    padded/trimmed to ``ends`` if given.

    Each input also gets its :func:`~cutpoint.encode.bt709_filter` (#290), as at export, so
    xfade and concat only see BT.709 tv-range frames tagged so: a clip exported before #290
    (BT.601 data, or HD without tags) no longer shifts colour next to a newer one. A clip
    with a BT.709 matrix tag only gets :data:`~cutpoint.encode.TAG_BT709` (no pixel changes):
    ffmpeg 9 writes the frames' primaries and transfer over the output tags, and xfade passes
    on the first input's, so one clip without them left the final without them.
    """
    fps = infos[0].fps
    fades = fades or [0.0] * len(infos)
    peaks = peaks or [""] * len(infos)
    chains = []
    for i, info in enumerate(infos):
        chains.append(_video_chain(i, info, infos[0]))
        end = ends[i] if ends else None
        chains.append(_audio_chain(i, info, fades[i], peaks=peaks[i], end=end))
    return chains, fps


def _video_chain(
    i: int, info: MediaInfo, ref: MediaInfo, trim: str = "", *, from_input: bool = False
) -> str:
    """``[v<i>]`` from ``info``'s clip (:func:`_movie`, turned upright), or with ``from_input``
    from input ``i`` (``-i``): ``ref``'s size and rate, BT.709 (see :func:`_normalize_inputs`);
    ``trim`` (a filter and ",") goes right after the rate.

    The order of the filters is for ffmpeg 7.1 (#1881). Its setpts takes the frame rate off its
    output: xfade refuses that, concat joins at no rate and tpad gives its clone no time of its
    own. So tpad comes before a setpts and an fps after the last one, which only sets the rate
    again (the frames are on its grid). And its scale ends the stream where the last frame
    starts, so an fps after it drops that frame: scale comes after them."""
    w, h, fps = ref.width, ref.height, ref.fps
    color = bt709_filter(info) or (TAG_BT709 if info.color_space == "bt709" else "")
    source = f"[{i}:V:0]"
    if not from_input:
        # A movie source keeps the file's timestamps, an -i input starts at the container
        # start, which sets where fps takes its frames. And a movie source ends where its last
        # frame starts, an -i input where it ends, so fps would drop that frame: one clone of
        # it marks the end.
        shift = f"setpts=PTS-{info.fstart:.6f}/TB," if info.fstart else ""
        turn = (MIRRORED if info.mirrored else UPRIGHT).get(info.rotation)
        upright = turn + UNTAG if turn else ""
        source = f"{_movie(info, 'V')}{upright}tpad=stop=1:stop_mode=clone,{shift}"
    return (
        f"{source}fps={fps},setpts=PTS-STARTPTS,fps={fps},{trim}"
        f"scale={w}:{h}:force_original_aspect_ratio=decrease:out_range=tv,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
        f"{color + ',' if color else ''}format=yuv420p,"
        f"settb=AVTB[v{i}]"
    )


@dataclass
class _Final:
    """The final the runs of :func:`_write_mp4` make (:func:`_naming`): ``clips_dir`` holds its
    clips, ``earlier``: a file of its name was there before; ``retried`` once one of its runs
    stalled and was run again, the one stall retry of the whole final (:func:`_run_watched`;
    ``lock``: the peak measurements run in threads); ``failed``: the error that ended the run
    (:func:`_failed`), so the measurements still queued behind it start no ffmpeg."""

    path: Path
    clips_dir: Path
    earlier: bool
    retried: bool = False
    failed: FFmpegStalled | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


_FINAL: ContextVar[_Final | None] = ContextVar("assemble_final", default=None)


@contextmanager
def _naming(final: Path, clips_dir: Path) -> Iterator[None]:
    """Make ``final`` (from ``clips_dir``) the final of the runs in the block: their stall
    warnings and errors name it, and they share its one stall retry."""
    token = _FINAL.set(_Final(final, clips_dir.resolve(), final.exists()))
    try:
        yield
    finally:
        _FINAL.reset(token)


def _run_watched(
    args: list[str],
    out: Path,
    length: float,
    *,
    cwd: Path | None = None,
    enc: VideoEncoder | None = None,
) -> str:
    """``run(args)`` that writes ``out`` (``length`` s; for a pass that writes no file, what it
    reads) under the stall watchdog of the clip export (#2088,
    :func:`cutpoint.encode._run_watched`): ffmpeg is stopped after
    :func:`~cutpoint.ffmpeg_utils.stall_window` without CPU or disk activity, or after
    :data:`CAP_FACTOR` times ``length`` (at least :data:`CAP_MIN_S`). The first stall of any
    run of the final (:func:`_naming`; without one, of this call) gets one WARNING
    (``export_stalled``) and that run once more: an auto-chosen GPU ``enc`` by
    :func:`encode_with_fallback` on the CPU, any other at once with the same command. A second
    stall, in that run or a later one, ends the run. ``CUTPOINT_STALL_TIMEOUT=0``: run
    unwatched, as before.

    Raises:
        FFmpegStalled: If a run of the final stalled a second time (``final``, the text says
            what to do), or for the GPU retry (not ``final``).
    """
    stall_s = ffmpeg_utils.stall_window()
    if stall_s is None:
        return run(args, cwd=cwd)
    watch = Watch(out.name, max(CAP_MIN_S, CAP_FACTOR * length), stall_s)
    final = _FINAL.get() or _Final(out, out.parent.resolve(), earlier=False)
    try:
        return run(args, cwd=cwd, watch=watch)
    except FFmpegStalled as err:
        if err.final:
            raise
        on_cpu = enc is not None and enc.kind != "cpu" and get_config().video_encoder == "auto"
        _retry_stall(err, final, "again on the CPU (libx264)" if on_cpu else "again")
        if on_cpu:
            raise  # encode_with_fallback redoes it with libx264: that is the retry
    try:
        return run(args, cwd=cwd, watch=watch)
    except FFmpegStalled as err:
        if err.final:
            raise
        raise _failed(err, final) from err


def _failed(err: FFmpegStalled, final: _Final) -> FFmpegStalled:
    """:func:`_stalled_again` of ``err``, kept in ``final`` (the first one) for the
    measurements that are still queued (:func:`_measure_watched`)."""
    again = _stalled_again(err, final)
    with final.lock:
        final.failed = final.failed or again
        return final.failed


def _retry_stall(err: FFmpegStalled, final: _Final, again: str) -> None:
    """The first stall of any run of ``final``: claim its one retry and warn
    (``export_stalled``); called in the ``except`` of ``err``. A later one, also in another
    thread at the same time, raises :func:`_failed`."""
    with final.lock:
        second = final.retried
        final.retried = True
    if second:
        raise _failed(err, final) from err
    message = (
        f"{final.path.name}: ffmpeg {_stall_what(err)} while assembling it; it was stopped and "
        f"that step is run {again} (retried once)"
    )
    jsonout.log_warn("export_stalled", message, [final.path], logger=logger)


def _measure_watched[T](
    measure: Callable[[Watch | None], T], src: Path, seconds: float, final: _Final | None = None
) -> T:
    """``measure(watch)``, a measurement of ``seconds`` s of ``src`` that takes the stall
    watchdog (:func:`~cutpoint.ffmpeg_utils.measure_watch`, None when off), under the retry of
    ``final`` (default: that of :func:`_naming`, else of ``src``) as :func:`_run_watched`: the
    first stall of the final warns and the measurement is run again, a second ends the run;
    once it has ended (``final.failed``), a measurement still queued raises that error without
    starting ffmpeg."""
    watch = ffmpeg_utils.measure_watch(src.name, seconds)
    if watch is None:
        return measure(None)
    final = final or _FINAL.get() or _Final(src, src.parent.resolve(), earlier=False)
    for attempt in (1, 2):
        if final.failed is not None:
            raise final.failed
        try:
            return measure(watch)
        except FFmpegStalled as err:
            if err.final:
                raise
            if attempt == 1:
                _retry_stall(err, final, "again")
            else:
                raise _failed(err, final) from err
    raise AssertionError("unreachable")  # pragma: no cover - the loop returns or raises


def _stall_what(err: FFmpegStalled) -> str:
    """What ffmpeg did that got it stopped (:func:`_run_watched`)."""
    if err.kind == "stall":
        return f"showed no CPU or disk activity for {err.seconds:g} s"
    return f"ran {err.seconds:,.0f} s, its time limit,"


def _stalled_again(err: FFmpegStalled, final: _Final) -> FFmpegStalled:
    """The error of a final whose ffmpeg stalled a second time (:func:`_run_watched`): it
    names the folders it read and wrote (the project's for temporary clips) and what to do."""
    if err.kind == "stall":
        what = f"the second time {err.seconds:g} s without CPU or disk activity"
        longer = "To wait longer, set CUTPOINT_STALL_TIMEOUT=600; 0 turns this check off."
    else:
        what = f"the second time over its time limit of {err.seconds:,.0f} s"
        longer = "CUTPOINT_STALL_TIMEOUT=0 turns this check off."
    clips, out = final.clips_dir, final.path
    if clips.name.startswith(TEMP_PREFIX):  # assemble <project>: removed by now
        where = f"the project folder ({clips.parent})"
    else:
        where = f"the clips folder ({clips})"
    if out.resolve().parent not in (clips, clips.parent):  # by default <project>/final.mp4
        where += f" or the output folder ({out.parent})"
    kept = f"{out} is left as it was" if final.earlier else f"nothing was written to {out}"
    return FFmpegStalled(
        f"ffmpeg stopped making progress twice while assembling {out.name} ({what}); {kept}. "
        f"If {where} is on a network share or a disk that sleeps, use a local disk and run the "
        f"command again. {longer}",
        kind=err.kind,
        seconds=err.seconds,
        final=True,
    )


def _joined_length(infos: list[MediaInfo], fade: float | list[float] = 0.0) -> float:
    """How long the join of ``infos`` with ``fade`` (as :func:`clip_offsets`) is, in s."""
    return clip_offsets(infos, fade)[-1] + max(infos[-1].duration, infos[-1].vduration)


def _run_graph(
    graph: str,
    out: Path,
    args: list[str],
    length: float,
    *,
    enc: VideoEncoder | None = None,
) -> None:
    """Run ffmpeg with ``graph`` as its filter graph and ``args`` (inputs and outputs), the
    graph read from a hidden script file next to ``out``, removed afterwards, also on failure.
    A join's graph has a chain per clip: inline, about 100 clips took the command past the
    32,767 characters Windows allows (#1480). Watched as :func:`_run_watched` (``out``
    ``length`` s long, ``enc``) says."""
    script = folders.new_temp(out.parent, f".{out.stem.lstrip('.')}", ".graph.txt")
    try:
        script.write_text(graph, encoding="utf-8")
        args = ["ffmpeg", "-y", "-v", "error", *filter_script_args(script), *args]
        _run_watched(args, out, length, enc=enc)
    finally:
        script.unlink(missing_ok=True)


def _encode(graph: str, out: Path, length: float) -> None:
    encode_with_fallback(lambda enc: _encode_with(enc, graph, out, length), "assemble")


def _encode_with(enc: VideoEncoder, graph: str, out: Path, length: float = 0.0) -> None:
    """Encode ``graph`` (it ends in ``[v]`` and ``[a]``) into ``out`` with ``enc``, watched as
    :func:`_run_watched` says (``length`` s, 0: the cap is :data:`CAP_MIN_S`)."""
    if enc.upload:  # the graphs end in [v]: hand the frames to the GPU encoder
        graph += f";[v]{enc.upload}[vgpu]"
    args = [
        "-map",
        "[vgpu]" if enc.upload else "[v]",
        "-map",
        "[a]",
        *enc.args(),
        "-color_range",
        "tv",
        # Every input is BT.709 after _normalize_inputs; the tags say so, whatever the first
        # clip carried (a BT.709 clip's frames already are, so no pixel changes).
        *BT709_TAGS,
        *AUDIO_OUT,
        "-movflags",
        "+faststart",
        str(out),
    ]
    _run_graph(graph, out, args, length, enc=enc)


def concat_copy(
    files: list[Path],
    out: Path,
    infos: list[MediaInfo],
    fades: list[float] | None = None,
    peaks: list[str] | None = None,
) -> None:
    """Join with the concat demuxer (inputs must share video parameters, see
    :meth:`~cutpoint.ffmpeg_utils.MediaInfo.concat_key`): the video is
    stream-copied, the audio rebuilt from the clips and encoded once.

    Stream-copied AAC does not join cleanly: each later clip's priming frame (1024 samples)
    plays at its cut, and the first clip's priming delays the copied video by as much. So
    each clip's audio is decoded (its edit list applied), given an edge fade where its
    ``fades`` is > 0 and the ``peaks`` filters (:func:`peak_filters`), and padded/trimmed to
    where its video ends on the join (:func:`cut_audio_ends`). ``-copyts`` keeps the first
    clip's video at 0, as it is in the clip. The audio is read inside the filter graph
    (:func:`_movie`), so the command has one input however many clips there are (#1480).
    """
    lines = ["file '" + f.resolve().as_posix().replace("'", "'\\''") + "'" for f in files]
    fades = fades or [0.0] * len(files)
    peaks = peaks or [""] * len(files)
    ends = cut_audio_ends(infos)
    chains = [
        _audio_chain(i, info, fades[i], peaks=peaks[i], end=ends[i]) for i, info in enumerate(infos)
    ]
    graph = ";".join(chains) + ";" + "".join(f"[a{i}]" for i in range(len(files)))
    listing = folders.new_temp(out.parent, f".{out.stem.lstrip('.')}", ".concat.txt")
    args = ["-copyts", "-f", "concat", "-safe", "0", "-i", str(listing)]
    args += ["-map", "0:V:0", "-map", "[a]", "-c:v", "copy", *AUDIO_OUT]
    try:
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _run_graph(
            f"{graph}concat=n={len(files)}:v=0:a=1[a]",
            out,
            [*args, "-movflags", "+faststart", str(out)],
            _joined_length(infos),
        )
    finally:
        listing.unlink(missing_ok=True)


def concat_reencode(
    files: list[Path],
    infos: list[MediaInfo],
    out: Path,
    fades: list[float] | None = None,
    peaks: list[str] | None = None,
) -> None:
    """Join clips with differing parameters by normalising and re-encoding.

    Each clip's audio is padded/trimmed to :func:`cut_audio_ends`, as in :func:`concat_copy`:
    concat starts the next clip after the longer of its streams, and the last clip's audio
    ends with its video."""
    chains, _ = _normalize_inputs(infos, fades, peaks, cut_audio_ends(infos))
    pairs = "".join(f"[v{i}][a{i}]" for i in range(len(files)))
    graph = ";".join(chains) + f";{pairs}concat=n={len(files)}:v=1:a=1[v][a]"
    _encode(graph, out, _joined_length(infos))


def cut_audio_ends(infos: list[MediaInfo]) -> list[float]:
    """Where each clip's audio ends on a cut join: where the next clip starts (its container
    ``duration``, as in :func:`clip_offsets`), and the last clip's at the end of its video, so
    the joined audio is as long as the video."""
    return [i.duration for i in infos[:-1]] + [infos[-1].vduration]


def crossfade_duration(infos: list[MediaInfo], fade: float, fps: Fraction | None = None) -> float:
    """The crossfade :func:`crossfade` uses for ``fade``: rounded to whole output frames (``fps``,
    default the first clip's rate, as :func:`_normalize_inputs`), at least one frame and at most
    45% of the shortest clip. xfade works in whole frames, so acrossfade and :func:`clip_offsets`
    (final.srt) get the same rounded value; xfade shorter than a frame cuts the video short.
    Returns 0 when one frame is more than 45% of the shortest clip: no room to fade.
    """
    room = 0.45 * min(i.vduration for i in infos)
    fps = infos[0].fps if fps is None else fps
    if fps <= 0:
        return min(fade, room)
    most = math.floor(room * fps + 1e-9)
    if most < 1:
        return 0.0
    nearest = math.floor(fade * fps + 0.5)
    frames = min(max(nearest, 1), most)
    used = float(frames / fps)
    if nearest < 1:
        logger.info("Crossfade %.3fs is shorter than one frame; using %.3fs", fade, used)
    return used


def audio_cut_point(fade: float, fps: Fraction) -> float:
    """Where in a ``fade`` s crossfade (whole frames, :func:`crossfade_duration`) the audio
    cuts with ``audio_transition="cut"``: the middle, rounded down to a whole frame, so
    final.mp4 and the timelines (:func:`~cutpoint.timeline.write_otio`) cut on the same frame."""
    if fps <= 0:
        return fade / 2
    return float(Fraction(int(fade * fps + Fraction(1, 2)) // 2) / fps)


CUT_FADE = 0.02  # s: the fade on each side of a hard audio cut inside a video crossfade


def crossfade(
    files: list[Path],
    infos: list[MediaInfo],
    out: Path,
    fade: float | list[float],
    peaks: list[str] | None = None,
    audio: str = "crossfade",
    fades: list[float] | None = None,
) -> float | list[float]:
    """Join clips with xfade over ``fade`` s, as returned by :func:`crossfade_duration` (> 0),
    with the ``peaks`` filters (:func:`peak_filters`). Returns ``fade``.

    ``fade`` can also be a list with one value per join (:func:`join_fade`), 0 for a Cut join:
    its video and audio join back to back, and ``fades`` are the clips' edge fades on every
    edge that is no audio crossfade.

    ``audio="crossfade"`` joins the audio with acrossfade over the same ``fade``.
    ``audio="cut"`` joins it with hard cuts at :func:`audio_cut_point` into each fade instead:
    the outgoing clip's audio runs that far into the fade and the incoming clip's starts that
    far in, so each clip's audio stays on its video and the audio is as long as the video. Each
    cut gets a :data:`CUT_FADE` fade on both sides against clicks, and ``fades`` are the clips'
    edge fades, as on cuts (:func:`_edge_fades`).

    Times are written to the microsecond, not the millisecond (8 frames at 24 fps are
    0.333333 s), so acrossfade matches the frame-rounded fade. xfade starts at the first
    frame at or after ``offset``, and the frames of a previous xfade can sit a microsecond
    early (rounded timestamps add up), so each offset is passed half a frame early: the fade
    still starts on the frame :func:`clip_offsets` puts it on.

    Each clip's audio is padded/trimmed to its video (``vduration``), which xfade and
    :func:`clip_offsets` follow, so audio that runs on cannot push the later clips late.

    :func:`crossfade_copy` is the faster join of the same result; this is its fallback."""
    graph = ";".join(_crossfade_chains(infos, fade, peaks, audio, fades))
    _encode(graph, out, _joined_length(infos, fade))
    return fade


def _crossfade_chains(
    infos: list[MediaInfo],
    fade: float | list[float],
    peaks: list[str] | None,
    audio: str,
    fades: list[float] | None,
    *,
    video: bool = True,
) -> list[str]:
    """The filter chains of :func:`crossfade` (``[v]`` and ``[a]``), to join with ";".

    ``video=False`` leaves out the video chains (``[a]`` only), for :func:`crossfade_copy`:
    the audio is the same graph, so it decodes to the same samples."""
    if video:
        chains, fps = _normalize_inputs(infos, fades if audio == "cut" else None, peaks)
    else:
        fps = infos[0].fps
        edges = (fades if audio == "cut" else None) or [0.0] * len(infos)
        filters = peaks or [""] * len(infos)
        chains = [_audio_chain(i, info, edges[i], peaks=filters[i]) for i, info in enumerate(infos)]
    last = len(infos) - 1
    joins = per_join(fade, len(infos))
    before, after = [0.0, *joins], [*joins, 0.0]  # each clip's crossfades, 0 for a cut or none
    if audio == "cut":
        for i, info in enumerate(infos):
            start = audio_cut_point(before[i], fps) if before[i] > 0 else 0.0
            end = info.vduration
            if after[i] > 0:
                end = info.vduration - after[i] + audio_cut_point(after[i], fps)
            edge = min(CUT_FADE, (end - start) / 2)
            chains.append(
                f"[a{i}]apad,atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS"
                + (f",afade=t=in:d={edge:.6f}" if before[i] > 0 else "")
                + (f",afade=t=out:st={end - start - edge:.6f}:d={edge:.6f}" if after[i] > 0 else "")
                + f"[at{i}]"
            )
        pairs = "".join(f"[at{i}]" for i in range(len(infos)))
        chains.append(f"{pairs}concat=n={len(infos)}:v=0:a=1[a]")
    else:
        for i, info in enumerate(infos):
            # a clip padded to its video gets its edge fade on the sides that are no crossfade
            edges = ""
            if isinstance(fade, list) and fades:
                edges = audio_fade_filter(
                    info.vduration,
                    fades[i],
                    info.audio_duration,
                    fade_in=before[i] == 0,
                    fade_out=after[i] == 0,
                )
            chains.append(
                f"[a{i}]apad,atrim=end={info.vduration:.6f}"
                f"{edges or ',asetpts=PTS-STARTPTS'}[at{i}]"
            )
    half_frame = 0.5 / float(fps) if fps > 0 else 0.0
    vprev, aprev = "v0", "at0"
    offsets = clip_offsets(infos, fade)
    for i in range(1, len(infos)):
        offset = max(offsets[i] - half_frame, 0.0)
        vout, aout = ("v", "a") if i == last else (f"vx{i}", f"ax{i}")
        join = joins[i - 1]
        if video:
            how = (
                f"xfade=transition=fade:duration={join:.6f}:offset={offset:.6f}"
                if join > 0
                else "concat=n=2:v=1:a=0"
            )
            chains.append(f"[{vprev}][v{i}]{how}[{vout}]")
        if audio != "cut":
            how = f"acrossfade=d={join:.6f}" if join > 0 else "concat=n=2:v=0:a=1"
            chains.append(f"[{aprev}][at{i}]{how}[{aout}]")
        vprev, aprev = vout, aout
    return chains


# --------------------------------------------------------------------------- stream-copied crossfade
COPY_MAX_SHARE = 0.6  # re-encoding more of the frames than this: crossfade() is as fast


@dataclass(frozen=True)
class VideoPackets:
    """A clip's video packets, as :func:`crossfade_copy` needs them: ``frames`` packets (one
    per frame), the frame indexes of its ``keys`` and their ``key_times`` (s from the file
    start, as ``-ss`` reads them), the stream ``time_base`` and the hash of its ``extradata``
    (the encoder settings, which every piece of a stream-copied join must share), and the
    file's ``duration`` (s), where the concat demuxer starts the next piece."""

    frames: int
    keys: tuple[int, ...]
    key_times: tuple[float, ...]
    time_base: Fraction
    extradata: str
    duration: float = 0.0


def _video_packets(path: Path, fps: Fraction) -> VideoPackets | None:
    """The :class:`VideoPackets` of ``path`` (one ffprobe run), or None when its video is not
    constant ``fps`` (timestamps one frame apart) starting on a keyframe.

    Raises:
        FFmpegError: If ffprobe fails.
    """
    data = ffprobe_json(
        path,
        streams="V:0",
        entries="packet=pts,flags:stream=time_base,extradata_hash:format=start_time,duration",
        options=("-show_data_hash", "MD5"),
        timeout=None,  # lists every packet: a long clip on slow storage takes its time
    )
    streams, packets = data.get("streams") or [], data.get("packets") or []
    if not streams or not packets or any("pts" not in p for p in packets):
        return None
    tb = Fraction(streams[0].get("time_base") or "0")
    if tb <= 0 or fps <= 0 or "K" not in packets[0].get("flags", ""):
        return None
    step = 1 / (tb * fps)  # ticks per frame
    pts = sorted(int(p["pts"]) for p in packets)
    if step.denominator != 1:
        return None
    for n, (a, b) in enumerate(pairwise(pts)):
        if b - a != step:
            logger.debug("%s: frame %d is %d ticks after the one before, not %s", path.name,
                         n + 1, b - a, step)  # fmt: skip
            return None
    start = float(data.get("format", {}).get("start_time") or 0)
    keyed = sorted(int(p["pts"]) for p in packets if "K" in p.get("flags", ""))
    if keyed[0] != pts[0]:
        return None
    return VideoPackets(
        frames=len(pts),
        keys=tuple(int((k - pts[0]) / step) for k in keyed),
        key_times=tuple(float(k * tb) - start for k in keyed),
        time_base=tb,
        extradata=str(streams[0].get("extradata_hash") or ""),
        duration=float(data.get("format", {}).get("duration") or 0),
    )


def _why_no_copy(
    infos: list[MediaInfo], packets: list[VideoPackets | None] | None = None
) -> str | None:
    """Why the clips cannot be joined by :func:`crossfade_copy`, or None if they can.

    The clips (``infos``) must be H.264 4:2:0 of the first one's size and rate, without a
    display rotation or mirror (the re-encoded fades turn it upright, the copied video keeps or
    loses the tag, #1902, #1936), tagged BT.709 TV range (the join's frames are, see
    :func:`_normalize_inputs`). With their ``packets``, also constant rate from a keyframe, as
    many frames as their video lasts, and one time base and set of encoder settings."""
    if len(infos) < 2 or infos[0].fps <= 0:
        return "fewer than two clips or no frame rate"
    ref = infos[0]
    for info in infos:
        name = info.path.name
        if info.vcodec != "h264" or info.pix_fmt != "yuv420p":
            return f"{name} is not H.264 yuv420p"
        if info.rotation:  # a copied clip would keep or lose its display matrix (#1902)
            return f"{name} has a display rotation of {info.rotation} degrees"
        if info.mirrored:
            return f"{name} has a display matrix that mirrors the picture"
        if (info.width, info.height, info.fps) != (ref.width, ref.height, ref.fps):
            return f"{name} differs from {ref.path.name} in size or frame rate"
        tags = (info.color_space, info.color_primaries, info.color_transfer, info.color_range)
        if tags != ("bt709", "bt709", "bt709", "tv") or bt709_filter(info):
            return f"{name} is not tagged BT.709 TV range"
    for info, p in zip(infos, packets or [], strict=False):
        name = info.path.name
        if p is None:
            return f"{name} is not constant frame rate from a keyframe"
        assert packets is not None and packets[0] is not None  # p is one of them, the first first
        if p.frames != round(info.vduration * float(ref.fps)):
            return f"{name} has {p.frames} frames for {info.vduration:.3f}s of video"
        if p.time_base != packets[0].time_base or p.time_base.numerator != 1:
            return f"{name} has another time base"
        if p.extradata != packets[0].extradata:
            return f"{name} was encoded with other settings than {ref.path.name}"
    return None


@dataclass(frozen=True)
class Body:
    """Frames [``start``, ``end``) of clip ``clip``, stream-copied (``start`` a keyframe, and
    ``end`` one or the clip's end)."""

    clip: int
    start: int
    end: int


@dataclass(frozen=True)
class Run:
    """Re-encoded crossfades from clip ``i`` frame ``s`` (a keyframe) to clip ``j`` frame
    ``e`` (exclusive; a keyframe or the clip's end): every join between them, and clips with
    no frames to copy between their fades whole."""

    i: int
    s: int
    j: int
    e: int


def run_frames(run: Run, frames: list[int], fade_frames: int) -> int:
    """How many output frames ``run`` makes: its clips' frames, less one fade per join."""
    inside = frames[run.i] - run.s + sum(frames[run.i + 1 : run.j]) + run.e
    return inside - (run.j - run.i) * fade_frames


def fade_copy_plan(
    packets: list[VideoPackets], fade_frames: int | list[int]
) -> list[Body | Run] | None:
    """The pieces of a crossfade join of clips with ``packets`` over ``fade_frames``, in order;
    a list gives each join its own (0: a cut, at most one other value).

    Each clip is copied from its first keyframe at or after the fade in, up to its last keyframe
    at or before the fade out; the fades between are re-encoded (:class:`Run`). A side with no
    fade (the first clip's start, the last clip's end, a cut) is copied to its edge. A clip with
    no frames left to copy between two fades stays in the run. Returns None when more than
    :data:`COPY_MAX_SHARE` of the output would be re-encoded.
    """
    frames = [p.frames for p in packets]
    last = len(packets) - 1
    joins = per_join(fade_frames, len(packets))
    pieces: list[Body | Run] = []
    opened: tuple[int, int] | None = None  # (clip, frame) the current run starts at
    for k, p in enumerate(packets):
        fade_in, fade_out = joins[k - 1] if k > 0 else 0, joins[k] if k < last else 0
        head = next((f for f in p.keys if f >= fade_in), p.frames) if fade_in else 0
        tail = max(f for f in p.keys if f <= p.frames - fade_out) if fade_out else p.frames
        if fade_in and fade_out and head >= tail:
            continue  # nothing to copy: the run goes on through this clip
        if opened is not None:
            pieces.append(Run(opened[0], opened[1], k, min(head, p.frames)))
        if head < tail:
            pieces.append(Body(k, head, tail))
        opened = (k, tail) if fade_out else None
    total = sum(frames) - sum(joins)
    encoded = sum(run_frames(r, frames, joins[r.i]) for r in pieces if isinstance(r, Run))
    return None if encoded > COPY_MAX_SHARE * total else pieces


def _encode_run(
    enc: VideoEncoder,
    files: list[Path],
    infos: list[MediaInfo],
    packets: list[VideoPackets],
    run_: Run,
    fade: float | list[float],
    out: Path,
) -> None:
    """Encode ``run_`` into ``out`` with ``enc``: :func:`crossfade`'s video graph over its
    clips, the first read from its keyframe ``s`` on, the last cut at frame ``e``. A run holds
    no Cut join, so all its fades (``fade``, as in :func:`crossfade`) are the same.

    The movie time scale is the clips' too: in the default 1000 Hz, a window that is no whole
    number of milliseconds (44 frames at 60 fps) gets a rounded duration, and the concat
    demuxer starts the next piece that much early. Only the first clip is an ``-i`` input, for
    its ``-ss``; a run of many short clips stays one short command too (#1480)."""
    fps = infos[0].fps
    half = 0.5 / float(fps)
    offsets = clip_offsets(infos, fade)
    join = per_join(fade, len(infos))[run_.i]
    t0 = offsets[run_.i] + run_.s / float(fps)
    args: list[str] = []
    first = packets[run_.i]
    if run_.s > 0:  # half a frame early: the keyframe is the first kept
        args += ["-ss", f"{first.key_times[first.keys.index(run_.s)] - half:.6f}"]
    args += ["-i", str(files[run_.i])]
    chains = []
    for n, k in enumerate(range(run_.i, run_.j + 1)):
        trim = f"trim=end_frame={run_.e}," if k == run_.j and run_.e < packets[k].frames else ""
        chains.append(_video_chain(n, infos[k], infos[0], trim, from_input=n == 0))
    vprev, last = "v0", run_.j - run_.i
    for n in range(1, last + 1):
        offset = max(offsets[run_.i + n] - t0 - half, 0.0)
        vout = "v" if n == last else f"vx{n}"
        chains.append(
            f"[{vprev}][v{n}]xfade=transition=fade:duration={join:.6f}:offset={offset:.6f}[{vout}]"
        )
        vprev = vout
    graph = ";".join(chains)
    if enc.upload:
        graph += f";[v]{enc.upload}[vgpu]"
    frames = [q.frames for q in packets]
    fade_frames = round(join * float(fps))
    count = run_frames(run_, frames, fade_frames)
    args += [
        "-map",
        "[vgpu]" if enc.upload else "[v]",
        "-frames:v",
        str(count),
        "-an",
        *enc.args(),
        "-color_range",
        "tv",
        *BT709_TAGS,
        "-video_track_timescale",
        str(packets[0].time_base.denominator),
        "-movie_timescale",
        str(packets[0].time_base.denominator),
        str(out),
    ]
    _run_graph(graph, out, args, count / float(fps), enc=enc)


def _extract_body(file: Path, body: Body, p: VideoPackets, fps: Fraction, out: Path) -> None:
    """Stream-copy frames [``body.start``, ``body.end``) of ``file`` into ``out`` (video only).

    The segment muxer cuts on the keyframes at those frames (half a frame early, so the
    keyframe opens the piece) and the middle piece is kept: packet-exact, unlike the concat
    demuxer's inpoint/outpoint, which cut on decoding timestamps. The movie time scale is the
    clip's, as in :func:`_encode_run`. The run writes every piece of the clip, so it is
    watched (:func:`_run_watched`) for the clip's length."""
    timescale = p.time_base.denominator
    half = 0.5 / float(fps)
    cuts = [p.key_times[p.keys.index(f)] - half for f in (body.start, body.end) if 0 < f < p.frames]
    cuts = cuts or [p.duration + 1]  # a whole clip between two Cut joins: one piece
    # Relative pattern run in out's folder: a % in the project path is no template field.
    _run_watched([
        "ffmpeg", "-y", "-v", "error", "-i", str(file.resolve()), "-map", "0:V:0", "-c", "copy",
        "-f", "segment", "-segment_times", ",".join(f"{t:.6f}" for t in cuts),
        "-reset_timestamps", "1", "-segment_format", "mp4",
        "-segment_format_options", f"video_track_timescale={timescale}:movie_timescale={timescale}",
        f"{out.stem}.%d.mp4",
    ], out, p.duration, cwd=out.parent)  # fmt: skip
    keep = 1 if body.start > 0 else 0
    for n in range(len(cuts) + 1):
        piece = out.with_name(f"{out.stem}.{n}.mp4")
        if n == keep:
            if not piece.exists():
                raise FFmpegError(f"the segment muxer wrote no piece {n} of {file.name}")
            piece.replace(out)
        else:
            piece.unlink(missing_ok=True)


def _piece_ok(
    piece: Path, fps: Fraction, frames: int, ref: VideoPackets, timed: bool = True
) -> bool:
    """Whether ``piece`` has ``frames`` constant-rate frames from a keyframe and ``ref``'s
    time base and encoder settings, so the concat demuxer can join it to the others; if
    ``timed``, also a duration of those frames to half a tick (where the next piece starts).
    Says why not at DEBUG."""
    got = _video_packets(piece, fps)
    want = frames / float(fps)
    if got is None:
        why = "not constant frame rate from a keyframe"
    elif got.frames != frames:
        why = f"{got.frames} frames, not {frames}"
    elif (got.time_base, got.extradata) != (ref.time_base, ref.extradata):
        why = "another time base or encoder settings"
    elif timed and abs(got.duration - want) > float(ref.time_base) / 2 + 1e-6:
        why = f"lasts {got.duration:.6f}s, not {want:.6f}s"
    else:
        return True
    logger.debug("Crossfade: piece %s does not check out: %s", piece.name, why)
    return False


def _write_pieces(listing: Path, pieces: list[tuple[Path, int]], fps: Fraction) -> None:
    """Write the concat demuxer's ``listing`` of ``pieces`` (file, frames), in order.

    The demuxer starts each piece where the ones before it end, adding their durations in
    whole microseconds: a piece of no whole number of them (44 frames at 60 fps, 733333.33 us)
    would count short, and after 17 such at 60 fps the next piece starts a tick early. Each piece
    gets a ``duration`` from the frame grid, rounded so that the sums are the grid times to
    half a microsecond (``T_k`` = the frames before piece ``k`` / ``fps``)."""
    lines, before = [], 0
    for piece, frames in pieces:
        start, end = (round(Fraction(n) / fps * 10**6) for n in (before, before + frames))
        lines.append("file '" + piece.resolve().as_posix().replace("'", "'\\''") + "'\n")
        lines.append(f"duration {(end - start) // 10**6}.{(end - start) % 10**6:06d}\n")
        before += frames
    listing.write_text("".join(lines), encoding="utf-8")


def _no_copy(why: str) -> bool:
    logger.info("Crossfade: re-encoding the whole video (%s)", why)
    return False


def crossfade_copy(
    files: list[Path],
    infos: list[MediaInfo],
    out: Path,
    fade: float | list[float],
    peaks: list[str] | None = None,
    audio: str = "crossfade",
    fades: list[float] | None = None,
) -> bool:
    """:func:`crossfade` (same arguments) re-encoding only the video around the fades; Cut
    joins (``fade`` a list) are stream-copied on both sides.

    The clips' video between the fades is stream-copied from keyframe to keyframe
    (:func:`fade_copy_plan`; ``cutpoint clips`` forces keyframes near both ends of every clip,
    :func:`~cutpoint.encode.edge_keyframes`); the windows around the fades go through
    :func:`crossfade`'s video graph (:func:`_encode_run`). The audio is :func:`crossfade`'s
    graph over the whole join, encoded once: the same samples, no seams at the pieces. The
    video has as many frames as :func:`crossfade`'s, so the timelines and final.srt match it.

    Returns:
        False, with one INFO line saying why and nothing written, when the clips cannot be
        joined so (:func:`_why_no_copy`, ``CUTPOINT_FADE_COPY=0``, too little to copy, a
        re-encoded window the copied video cannot join or an ffmpeg failure): call
        :func:`crossfade` then.
    """
    if paths.env("FADE_COPY") == "0":
        return _no_copy("CUTPOINT_FADE_COPY=0")
    if (why := _why_no_copy(infos)) is not None:
        return _no_copy(why)
    fps = infos[0].fps
    fade_frames = [round(f * float(fps)) for f in per_join(fade, len(infos))]
    work = out.with_name(f".{out.stem.lstrip('.')}.fadecopy")  # out may be hidden already
    listing = work / "pieces.txt"
    try:
        packets = [_video_packets(f, fps) for f in files]
        if (why := _why_no_copy(infos, packets)) is not None:
            return _no_copy(why)
        copyable = [p for p in packets if p is not None]
        plan = fade_copy_plan(copyable, fade_frames)
        if plan is None:
            return _no_copy(f"more than {COPY_MAX_SHARE:.0%} of the frames are near a fade")
        work.mkdir(exist_ok=True)
        frames = [p.frames for p in copyable]
        ref, cpu, encoded = copyable[0], False, 0
        pieces: list[tuple[Path, int]] = []  # (file, frames)
        for n, item in enumerate(plan):
            piece = work / f"{n:04d}.mp4"
            if isinstance(item, Body):
                _extract_body(files[item.clip], item, copyable[item.clip], fps, piece)
                if not _piece_ok(piece, fps, item.end - item.start, ref):
                    return _no_copy(
                        f"the copied video of {files[item.clip].name} does not check out"
                    )
            else:
                want = run_frames(item, frames, fade_frames[item.i])

                def encode(
                    enc: VideoEncoder, item: Run = item, piece: Path = piece
                ) -> VideoEncoder:
                    _encode_run(enc, files, infos, copyable, item, fade, piece)
                    return enc

                enc = (
                    encode(VideoEncoder("cpu")) if cpu else encode_with_fallback(encode, "assemble")
                )
                ok = _piece_ok(piece, fps, want, ref)
                if not ok and enc.kind != "cpu":  # a GPU encoder's settings are not the clips'
                    cpu = True  # libx264 for this window and the rest
                    encode(VideoEncoder("cpu"))
                    ok = _piece_ok(piece, fps, want, ref)
                if not ok:
                    return _no_copy("a re-encoded fade does not check out")
                encoded += want
            pieces.append((piece, item.end - item.start if isinstance(item, Body) else want))
        _write_pieces(listing, pieces, fps)
        graph = ";".join(_crossfade_chains(infos, fade, peaks, audio, fades, video=False))
        total = sum(frames) - sum(fade_frames)
        _run_graph(graph, out, ["-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0:v:0",
                   "-map", "[a]", "-c:v", "copy", *AUDIO_OUT, "-movflags", "+faststart",
                   str(out)], total / float(fps))  # fmt: skip
        if not _piece_ok(out, fps, total, ref, timed=False):  # its audio may run on
            out.unlink(missing_ok=True)
            return _no_copy("the joined video does not check out")
    except FFmpegStalled:  # stalled twice (_run_watched): the run stops, no slower join after it
        out.unlink(missing_ok=True)
        raise
    except (FFmpegError, OSError) as err:
        out.unlink(missing_ok=True)
        lines = [line for line in str(err).splitlines() if line.strip()]
        return _no_copy(f"ffmpeg failed: {lines[-1] if lines else err}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    logger.info(
        "Crossfade: re-encoded %d of %d frames (%.0f%%), stream-copied the rest",
        encoded,
        total,
        100 * encoded / total,
    )
    return True


# --------------------------------------------------------------------------- captions
def _ass_time(t: float) -> str:
    cs = round(max(t, 0) * 100)
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


FALLBACK_CAPTION_FONT = "DejaVu Sans"


def caption_font() -> str:
    """Font family for burned-in captions: Arial on Windows, else fontconfig's sans-serif.

    Without ``fc-match`` (fontconfig) this logs a warning and returns
    :data:`FALLBACK_CAPTION_FONT`; ffmpeg's subtitle renderer needs fontconfig
    and an installed font to draw captions at all.
    """
    if sys.platform == "win32":
        return "Arial"
    exe = shutil.which("fc-match")
    if exe is None:
        logger.warning(
            "fc-match (fontconfig) not found: burned-in captions need fontconfig and a "
            "font, e.g. sudo apt install fontconfig fonts-dejavu-core; trying %r",
            FALLBACK_CAPTION_FONT,
        )
        return FALLBACK_CAPTION_FONT
    try:
        family = subprocess.run(
            [exe, "-f", "%{family}", "sans-serif"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        family = ""
    # "DejaVu Sans,DejaVu Sans Book": the first name; ',' would split the ASS style line.
    family = family.split(",")[0].strip()
    if not family:
        logger.warning(
            "fc-match found no sans-serif font: burned-in captions need one, e.g. "
            "sudo apt install fonts-dejavu-core; trying %r",
            FALLBACK_CAPTION_FONT,
        )
    return family or FALLBACK_CAPTION_FONT


def write_ass(chunks: list[tuple[float, float, str]], width: int, height: int, path: Path) -> None:
    """Bold, centred lower-third ASS subtitles (font: :func:`caption_font`)."""
    size = round(min(width, height) * 0.07)  # same visual size for 16:9 and 9:16
    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 0\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
        "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
        "MarginV, Encoding\n"
        f"Style: Default,{caption_font()},{size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,{max(2, size // 12)},1,2,40,40,{round(height * 0.2)},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
    )
    lines = []
    for s, e, text in chunks:
        clean = text.upper().replace("\\", "").replace("{", "(").replace("}", ")")
        lines.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},Default,,0,0,0,,{clean}")
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


# loudnorm alone did not guarantee the ceiling, and its linear mode only holds if
# measured true peak + gain stays below its TP target (at most 0 dBTP). A final with peaks
# near 0 dBFS that needs +8 dB never fits, and ffmpeg then silently switches to dynamic (AGC)
# mode, which re-levels the clips and undoes --compress-peaks (#523). So loudnorm only
# measures, and the gain to -14 LUFS is applied as a plain `volume`, followed by a limiter
# running at 192 kHz (4x oversampled, so inter-sample peaks are caught) that takes the
# peaks the gain pushes over the ceiling. Measured on the R6 montage: the limiter output is
# exact (-2.2 dBTP after resampling to 48 kHz), AAC at 192k then adds +1.2 dB but at 320k
# only +0.2 dB, so the normalised final is encoded at 320k. The result is measured after
# encoding; if the true peak is still above TP_CEILING, the limiter ceiling is lowered and
# the pass rerun.
LOUDNORM_I = -14.0  # LUFS target of --loudnorm
LOUDNORM_SHORT_LU = 1.0  # a final further below LOUDNORM_I than this logs a WARNING
LOUDNORM = "loudnorm=I=-14:TP=-1.0:LRA=11"  # measurement pass (and the fallback)
TP_CEILING = -1.5  # dBTP the final file must not exceed
LIMIT_START_DB = -2.3  # first limiter ceiling (dBFS at 192 kHz, before AAC)
FINAL_AUDIO_OUT = ["-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"]
LIMIT_MARGIN_DB = 0.3  # extra headroom when a pass has to be redone
LIMIT_PASSES = 3


def _stage_length(src: Path) -> float:
    """``src``'s length for the time limit of the final's loudness measurement (its
    :func:`probe`, which the passes over it already use); 0 when unwatched (no probe) or when
    it does not probe."""
    if ffmpeg_utils.stall_window() is None:
        return 0.0
    try:
        return probe(src).duration
    except (FFmpegError, ValueError, TypeError) as err:
        logger.debug("%s: no length for the stall check's time limit: %s", src.name, err)
        return 0.0


def loudnorm_filter(src: Path) -> str:
    """Measure ``src`` (loudnorm's first pass) and return a linear gain to LOUDNORM_I LUFS.

    The gain is a ``volume`` filter, never loudnorm's second pass, which falls back to
    dynamic mode when the peaks do not fit (#523); the limiter after it takes the peaks.
    The pass writes no file: it is watched (:func:`_run_watched`) for the length of ``src``
    (its :func:`probe`, which the later passes over ``src`` reuse); a ``src`` that does not
    probe gets the shortest cap, :data:`CAP_MIN_S`, and the pass still runs.
    """
    length = 0.0
    if ffmpeg_utils.stall_window() is not None:  # no probe when unwatched, as before
        try:
            length = probe(src).duration
        except (FFmpegError, ValueError, TypeError) as err:
            logger.debug("%s: no length for the stall check's time limit: %s", src.name, err)
    out = _run_watched(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(src),
            "-vn",
            "-af",
            f"{LOUDNORM}:print_format=json",
            "-f",
            "null",
            "-",
        ],
        src,
        length,
    )
    try:
        m = json.loads(out[out.rindex("{") : out.rindex("}") + 1])
        if m["input_i"] == "-inf":
            logger.info("Audio is silent; no loudness gain")
            return "anull"
        gain = LOUDNORM_I - float(m["input_i"])
        if not math.isfinite(gain):
            raise ValueError(m["input_i"])
    except (ValueError, KeyError):
        logger.warning("loudnorm measurement unparseable; using single-pass (dynamic) loudnorm")
        return LOUDNORM
    logger.info(
        "Loudness gain %+.1f dB (measured %.1f LUFS, true peak %s dBTP)",
        gain,
        float(m["input_i"]),
        m["input_tp"],
    )
    return f"volume={gain:.2f}dB"


def post_process(
    stage: Path,
    out: Path,
    loudnorm: bool,
    captions: list[srt.Cue] | None,
    limit_db: float = LIMIT_START_DB,
    ass: Path | None = None,
    dst: Path | None = None,
    limit: bool = False,
    gain: str | None = None,
    video_from: Path | None = None,
) -> None:
    """Apply loudness normalisation (+ true-peak limiter) and/or burned-in captions.

    ``limit`` without ``loudnorm`` runs the limiter alone (compressed peaks, see
    :func:`peak_filters`). ``captions`` are the cues burned in (none: no captions), timed to
    ``stage``. ffmpeg writes ``dst`` (default ``out``). The captions are burned in from
    ``ass`` if given (left as it is), else from a hidden temporary ASS file next to ``out``
    (:func:`~cutpoint.folders.new_temp`: never a file of the user's), removed afterwards, also
    on failure. ``gain`` is the :func:`loudnorm_filter` of ``stage`` when already measured.
    ``video_from`` is an earlier result of this function whose video (captions burned in) is
    stream-copied, so only the audio is processed again from ``stage``; ``captions`` is then
    ignored.
    """
    args = ["ffmpeg", "-y", "-v", "error", "-i", str(stage.resolve())]
    cwd, vf, tags, own_ass = None, None, [], None
    info = probe(stage)
    if loudnorm or limit:
        # loudnorm and the limiter's resampling can run the audio on past its input (about
        # 0.1 s seen, #473): it is trimmed back to where the video it was joined to ends.
        af = limiter_chain(limit_db, has_soxr())  # soxr when the ffmpeg build has it
        if loudnorm:
            af = f"{gain or loudnorm_filter(stage)},{af}"
        end = info.vstart + info.vduration
        a_args = ["-af", f"{af},atrim=end={end:.6f}", *FINAL_AUDIO_OUT]
    else:
        a_args = ["-c:a", "copy"]
    tail = [*a_args, "-movflags", "+faststart", str((dst or out).resolve())]
    if video_from is not None:
        args += ["-i", str(video_from.resolve()), "-map", "1:v:0", "-map", "0:a:0"]
    elif captions:
        if ass is None:  # written and removed in the try below
            ass = own_ass = folders.new_temp(out.parent, f".{out.stem}", ".ass")
        cwd = ass.parent  # relative path avoids Windows drive-colon escaping in filters
        vf = f"ass={filter_path(PurePath(ass.name))}"
        # A BT.709 join (re-encoded, see _encode_with) keeps its tags; a stream-copied join of
        # HDR, BT.601 or full-range clips is not BT.709, so it keeps the tags ffmpeg carries.
        if not color_kind(info) and not bt601_matrix(info) and info.color_range != "pc":
            tags = ["-color_range", "tv", *BT709_TAGS]
    try:
        if own_ass is not None and captions:
            write_ass(captions, info.width, info.height, own_ass)
            logger.info("Captions: %d chunks from the clips' subtitles", len(captions))
        target = dst or out
        if vf is None:
            _run_watched([*args, "-c:v", "copy", *tail], target, info.duration)
        else:
            encode_with_fallback(
                lambda enc: _run_watched(
                    [*args, "-vf", enc.chain(vf), *enc.args(), *tags, *tail],
                    target,
                    info.duration,
                    cwd=cwd,
                    enc=enc,
                ),
                out.name,
            )
    finally:
        if own_ass is not None:
            # A held file (a virus scanner) must not fail a finished encode or hide its error:
            # a leftover is hidden and never reused, the next run takes another name.
            with contextlib.suppress(OSError):
                own_ass.unlink(missing_ok=True)


def normalize_with_ceiling(
    stage: Path,
    out: Path,
    captions: list[srt.Cue] | None,
    dst: Path | None = None,
    loudnorm: bool = True,
) -> tuple[float, float]:
    """Loudnorm (unless not ``loudnorm``) + limiter, re-run with a lower ceiling until true
    peak <= TP_CEILING.

    ``captions`` and ``dst`` as for :func:`post_process`.

    Returns:
        Measured (integrated LUFS, true peak dBTP) of the final file.
    """
    limit_db = LIMIT_START_DB
    final = dst or out
    gain = loudnorm_filter(stage) if loudnorm else None  # measured once for every pass
    for attempt in range(1, LIMIT_PASSES + 1):
        if attempt > 1 and captions:
            # The captions are burned in already: keep that video and redo only the audio.
            redo = folders.new_temp(final.parent, f".{final.stem}", f".relimit{final.suffix}")
            try:
                post_process(
                    stage,
                    out,
                    loudnorm,
                    None,
                    limit_db,
                    dst=redo,
                    limit=not loudnorm,
                    gain=gain,
                    video_from=final,
                )
                redo.replace(final)
            finally:
                redo.unlink(missing_ok=True)
        else:
            post_process(
                stage,
                out,
                loudnorm,
                captions,
                limit_db,
                dst=dst,
                limit=not loudnorm,
                gain=gain,
            )
        lufs, tp = _measure_watched(
            lambda watch: measure_loudness(final, watch=watch), out, _stage_length(stage)
        )
        logger.info(
            "Loudness pass %d: %.1f LUFS, true peak %+.2f dBTP (limiter %.1f dBFS)",
            attempt,
            lufs,
            tp,
            limit_db,
        )
        if tp <= TP_CEILING:
            if loudnorm and -70 < lufs < LOUDNORM_I - LOUDNORM_SHORT_LU:
                msg = (
                    f"Final is {lufs:.1f} LUFS, {LOUDNORM_I - lufs:.1f} LU below "
                    f"{LOUDNORM_I:.0f}: the limiter takes the peaks the linear gain pushes over "
                    "the ceiling; --compress-peaks light|strong (if not used yet) leaves it "
                    "more room"
                )
                jsonout.log_warn("loudness_below_target", msg, logger=logger)
            return lufs, tp
        limit_db -= tp - TP_CEILING + LIMIT_MARGIN_DB
    msg = f"True peak {tp:+.2f} dBTP is still above {TP_CEILING:.1f} after {LIMIT_PASSES} passes"
    jsonout.log_warn("true_peak_over_ceiling", msg, [out], logger=logger)
    return lufs, tp


def exact_clips(clips_dir: Path, files: list[Path]) -> list[bool]:
    """Whether each file is an exact clip (its manifest entry has ``"exact": true``; renamed
    clips included, see :func:`~cutpoint.planning.manifest_entries`)."""
    by_file = manifest_entries(clips_dir, files)
    return [(by_file.get(f.name) or {}).get("exact") is True for f in files]


def hard_cuts(
    clips_dir: Path, files: list[Path], transition: str, kinds: list[str] | None
) -> list[str] | None:
    """``kinds`` (:func:`join_kinds`) with every join into or out of an exact clip
    (:func:`exact_clips`) a cut; ``kinds`` as it is when no join changes."""
    if len(files) < 2:
        return kinds
    exact = exact_clips(clips_dir, files)
    out = list(kinds) if kinds is not None else [transition] * (len(files) - 1)
    changed = 0
    for n, (a, b) in enumerate(pairwise(exact)):
        if (a or b) and out[n] != "cut":
            out[n] = "cut"
            changed += 1
    if not changed:
        return kinds
    logger.info("%d join(s) next to exact clips (word splices) are hard cuts", changed)
    return out


def _edge_fades(clips_dir: Path, files: list[Path], audio_fade: float) -> list[float]:
    """The audio edge fade to add to each clip: ``audio_fade`` where none is baked in, else 0;
    at most :data:`~cutpoint.planning.EXACT_AUDIO_FADE_S` for an exact clip."""
    baked = baked_fades(clips_dir, files)
    exact = exact_clips(clips_dir, files)
    fades = [
        0.0 if b > 0 else max(0.0, min(audio_fade, EXACT_AUDIO_FADE_S) if x else audio_fade)
        for b, x in zip(baked, exact, strict=True)
    ]
    n_add = sum(f > 0 for f in fades)
    logger.info(
        "Audio edge fades: %d clip(s) already faded (baked), %s",
        sum(b > 0 for b in baked),
        f"adding {audio_fade:g}s to {n_add}" if n_add else "adding none",
    )
    return fades


def _audio_key(info: MediaInfo) -> tuple:
    """The audio parameters :func:`_join` stream-copied clips used to have to share; clips
    that differ in them only (#1238) fall back to :func:`concat_reencode` if the copy fails."""
    return (info.acodec, info.sample_rate, info.channels, info.audio_streams)


def _join(
    files: list[Path],
    infos: list[MediaInfo],
    clips_dir: Path,
    out: Path,
    join: JoinOptions,
    *,
    peaks: list[str] | None = None,
    kinds: list[str] | None = None,
) -> float | list[float]:
    """Join ``files`` into ``out`` with cuts or crossfades as ``join`` says (its
    ``transition``, ``fade_dur``, ``audio_fade`` and ``audio_transition``; see :func:`assemble`);
    ``peaks`` are the per-clip :func:`peak_filters`, ``kinds`` each join's transition
    (:func:`join_kinds`), which replace ``transition``.

    Mixed joins take :func:`crossfade_copy`, else :func:`crossfade`, as all fades do.

    Returns:
        The crossfade duration used (0 for cuts), or one per join for mixed joins, for
        :func:`clip_offsets`.
    """
    transition, fade_dur, audio_fade = join.transition, join.fade_dur, join.audio_fade
    audio = join.audio_transition or default_audio_transition(transition)
    if len(files) > 1 and (transition == "fade" or kinds is not None):
        fade_dur = join_fade(infos, transition, fade_dur, kinds)
        transition = "fade" if fade_dur else "cut"
    if len(files) == 1 or transition == "cut":
        fades = _edge_fades(clips_dir, files, audio_fade)
        if len({i.concat_key() for i in infos}) == 1:
            try:
                concat_copy(files, out, infos, fades, peaks)
                return 0.0
            except FFmpegError as exc:
                if isinstance(exc, FFmpegStalled) or len({_audio_key(i) for i in infos}) == 1:
                    raise
                logger.debug("Stream copy failed on clips whose audio differs: %s", exc)
        logger.info("Clip parameters differ; re-encoding instead of stream copy")
        concat_reencode(files, infos, out, fades, peaks)
        return 0.0
    if transition == "fade":
        mixed = isinstance(fade_dur, list)
        fades = _edge_fades(clips_dir, files, audio_fade) if audio == "cut" or mixed else None
        used = fade_dur
        if not crossfade_copy(files, infos, out, fade_dur, peaks, audio, fades):
            used = crossfade(files, infos, out, fade_dur, peaks, audio, fades)
        logger.info(
            "Crossfade duration %.3fs%s%s",
            max(used) if isinstance(used, list) else used,
            f" on {sum(f > 0 for f in used)} of {len(used)} joins"
            if isinstance(used, list)
            else "",
            ", audio cut" if audio == "cut" else "",
        )
        return used
    raise ValueError(f"Unknown transition {transition!r}")


def _per_join_fade(infos: list[MediaInfo], kinds: list[str], fade_dur: float) -> list[float]:
    """The crossfade of each join of ``infos`` by its transition in ``kinds``, 0 for a cut.

    A Fade join with no room for one frame next to either clip (as :func:`crossfade_duration`)
    becomes a cut (one WARNING each, ``--json`` ``join_no_room``). The others share one length:
    :func:`crossfade_duration` over the clips they join."""
    fps = infos[0].fps
    fading = []
    for (a, b), kind in zip(pairwise(infos), kinds, strict=True):
        room = fps <= 0 or 0.45 * min(a.vduration, b.vduration) * fps + 1e-9 >= 1
        if kind == "fade" and not room:
            message = (
                f"One frame is more than 45% of {a.path.name} or {b.path.name}: no room for a "
                "crossfade; cutting between them"
            )
            jsonout.log_warn("join_no_room", message, [a.path, b.path], logger=logger)
        fading.append(kind == "fade" and room)
    clips = [i for n, i in enumerate(infos) if any(fading[max(n - 1, 0) : n + 1])]
    used = crossfade_duration(clips, fade_dur, fps) if clips else 0.0
    return [used if f else 0.0 for f in fading]


def join_fade(
    infos: list[MediaInfo], transition: str, fade_dur: float, kinds: list[str] | None = None
) -> float | list[float]:
    """The crossfade a join of ``infos`` uses (:func:`crossfade_duration`), 0 for cuts or one
    clip. A fade without room for one frame joins with cuts (one WARNING, ``--json``
    ``crossfade_no_room``).

    ``kinds`` (:func:`join_kinds`) replaces ``transition`` with each join's own and a fade
    without room becomes a cut at that join only (:func:`_per_join_fade`). The result is then
    a list with one value per join, or the one value when all joins came out the same, so
    such a join is the plain one."""
    if kinds is not None and len(infos) > 1:
        each = _per_join_fade(infos, kinds, fade_dur)
        return each[0] if len(set(each)) == 1 else each
    if transition != "fade" or len(infos) < 2:
        return 0.0
    used = crossfade_duration(infos, fade_dur)
    if used == 0:
        message = (
            "One frame is more than 45% of the shortest clip: no room for a crossfade; "
            "joining with cuts"
        )
        shortest = min(infos, key=lambda i: i.vduration)
        jsonout.log_warn("crossfade_no_room", message, [shortest.path], logger=logger)
    return used


def read_joins(path: Path) -> list[dict[str, str]]:
    """The entries of the joins file ``path`` (``assemble --joins``):
    ``{"joins": [{"from": "001_a.mp4", "to": "002_b.mp4", "transition": "cut"|"fade"}]}``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        jsonout.ArgumentError: If it is no such JSON, or a transition is neither.
    """
    try:
        data = cache.read_json(path)
    except ValueError as err:
        raise jsonout.ArgumentError(f"--joins: {err}") from None
    entries = data.get("joins") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise jsonout.ArgumentError(f'--joins: {path} needs an object with a "joins" list')
    joins = []
    for n, entry in enumerate(entries, 1):
        pair = [entry.get(k) if isinstance(entry, dict) else None for k in ("from", "to")]
        if not all(isinstance(name, str) for name in pair):
            raise jsonout.ArgumentError(f'--joins: join {n} needs "from" and "to" clip names')
        if (kind := entry.get("transition")) not in JOIN_TRANSITIONS:
            raise jsonout.ArgumentError(
                f"--joins: join {n} has transition {kind!r}, expected one of "
                f"{', '.join(JOIN_TRANSITIONS)}"
            )
        joins.append({"from": pair[0], "to": pair[1], "transition": kind})
    return joins


def join_kinds(
    files: list[Path], transition: str, joins: list[dict[str, str]] | None
) -> list[str] | None:
    """The transition of each join of ``files``: ``transition``, or the one of the ``joins``
    entry (:func:`read_joins`) naming the two clips, in this order and next to each other. An
    entry that names no such pair gets one WARNING (``--json`` ``join_unmatched``). None
    without ``joins``."""
    if joins is None:
        return None
    kinds = [transition] * (len(files) - 1)
    places = {(a.name, b.name): n for n, (a, b) in enumerate(pairwise(files))}
    for join in joins:
        pair = join["from"], join["to"]
        if pair in places:
            kinds[places[pair]] = join["transition"]
        else:
            message = (
                f"Join {pair[0]} to {pair[1]}: these clips are not next to each other in this "
                f"order, so it is ignored and the joins there use the default ({transition})"
            )
            jsonout.log_warn("join_unmatched", message, pair, logger=logger)
    return kinds


def _report_joins(
    files: list[Path], joins: list[dict[str, str]] | None, fade: float | list[float]
) -> None:
    """``--json`` output ``joins``: each pair of ``joins`` found in ``files``, with the
    transition it got (``fade``: as :func:`join_fade` returned it)."""
    if joins is None:
        return
    asked = {(j["from"], j["to"]) for j in joins}
    jsonout.output(
        "joins",
        [
            {"from": a.name, "to": b.name, "transition": "fade" if f > 0 else "cut"}
            for (a, b), f in zip(pairwise(files), per_join(fade, len(files)), strict=True)
            if (a.name, b.name) in asked
        ],
    )


JOIN_TRANSITIONS = ("cut", "fade")  # what a join of ``assemble --joins`` can be


def check_joins(raw: object) -> list[dict[str, str]]:
    """The cleaned ``joins`` of a review (``ui/review.json``): a clip pair by segment id (``a``
    then ``b``) and its ``transition``. The one rule set of ``cutpoint ui`` and
    ``assemble --sequence``; a broken rule raises ``ValueError`` with the message the UI shows."""
    if not isinstance(raw, list):
        raise ValueError("joins must be a list")
    if len(raw) > MAX_SEGMENTS:
        raise ValueError(f"at most {MAX_SEGMENTS} joins")
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise ValueError(f"join {i}: object expected")
        a, b, kind = item.get("a"), item.get("b"), item.get("transition")
        if not (
            isinstance(a, str) and isinstance(b, str) and all(0 < len(s) <= 64 for s in (a, b))
        ):
            raise ValueError(f"join {i}: a and b must be segment ids of 1-64 characters")
        if (a, b) in seen:
            raise ValueError(f"join {i}: the pair {a}, {b} is already set")
        seen.add((a, b))
        if not isinstance(kind, str) or kind not in JOIN_TRANSITIONS:
            raise ValueError(f"join {i}: transition must be 'cut' or 'fade'")
        out.append({"a": a, "b": b, "transition": kind})
    return out


def default_audio_transition(transition: str) -> str:
    """The audio transition that goes with the video ``transition``: ``cut`` with cuts,
    ``crossfade`` with fades."""
    return "crossfade" if transition == "fade" else "cut"


def check_transitions(transition: str, audio_transition: str | None) -> str | None:
    """Why ``audio_transition`` cannot go with ``transition``, or None if it can."""
    if audio_transition is not None and audio_transition not in AUDIO_TRANSITIONS:
        return f"unknown audio transition {audio_transition!r}"
    if transition == "cut" and audio_transition == "crossfade":
        return (
            "an audio crossfade needs a video fade (--transition fade): at a cut the clips "
            "have no audio past their ends to overlap"
        )
    return None


@dataclass(frozen=True)
class JoinOptions:
    """How :func:`assemble` joins the clips: the options of ``cutpoint assemble``, built once
    where a run starts (the CLI's ``assemble``, ``edit``) and passed down.

    Attributes:
        transition: ``cut`` or ``fade`` between the clips.
        fade_dur: Crossfade length (s) of ``fade``.
        loudnorm: Normalize the final loudness.
        captions: Burn in captions, from the clips' subtitles (those of final.srt).
        audio_fade: Audio fade in/out (s) added to each clip that has no fade baked in by
            ``cutpoint clips`` / ``cutpoint extend`` (0 = add none). Ignored when the audio
            crossfades (``transition="fade"`` by default), unless the join falls back to cuts
            (no room for a one-frame crossfade).
        compress_peaks: ``off``, ``light`` or ``strong``
            (:data:`~cutpoint.encode.PEAK_PRESETS`) compresses loud peaks and levels the clips
            that do not have it baked in; the final audio then always ends with the true-peak
            limiter (with or without ``loudnorm``).
        audio_transition: ``cut`` or ``crossfade`` (:data:`AUDIO_TRANSITIONS`); None follows
            ``transition`` (:func:`default_audio_transition`). ``crossfade`` needs
            ``transition="fade"``.
        output_format: :data:`OUTPUT_FORMATS`: ``mp4`` joins the clips; ``fcpxml`` or
            ``otio`` writes that timeline instead (see :func:`assemble`).
        joins: Entries of :func:`read_joins` for single joins; the others keep ``transition``.
            A Fade join uses ``audio_transition``, always a crossfade under
            ``transition="cut"``, and a Cut join an audio cut. ``audio_fade`` then applies to
            every edge without an audio crossfade.
    """

    transition: str = "cut"
    fade_dur: float = 0.25
    loudnorm: bool = False
    captions: bool = False
    audio_fade: float = 0.25
    compress_peaks: str = "off"
    audio_transition: str | None = None
    output_format: str = "mp4"
    joins: list[dict[str, str]] | None = None


def _check_join(join: JoinOptions) -> None:
    """Refuse an ``audio_transition`` that does not go with the ``transition`` of ``join``, and
    an unknown ``output_format``.

    Raises:
        ValueError: Naming the problem.
    """
    if (why := check_transitions(join.transition, join.audio_transition)) is not None:
        raise ValueError(why)
    if join.output_format not in OUTPUT_FORMATS:
        raise ValueError(f"unknown output format {join.output_format!r}")


def assemble(clips_dir: Path, out: Path | None = None, *, join: JoinOptions | None = None) -> Path:
    """Assemble ``clips_dir`` into ``out`` as ``join`` says (None: the defaults of
    :class:`JoinOptions`), or write its timeline instead.

    ``join.output_format`` (:data:`OUTPUT_FORMATS`): ``mp4`` joins the clips into ``out`` and
    writes no timeline. ``fcpxml`` or ``otio`` writes only ``<out stem>.fcpxml`` or ``.otio``
    next to where ``out`` would be, referencing the clips as they are: nothing is joined or
    encoded, so ``loudnorm``, ``captions``, ``audio_fade`` and
    ``compress_peaks`` do not apply. The timeline has the cuts or crossfades the join would
    have.

    Subtitles ``<out>.srt`` are written from the clips' cached source transcripts
    (see :func:`cutpoint.srt.write_final_srt`), timed to the joined video (the timeline).

    Like ``clips``, a replace of ``clips_dir`` killed hard is first finished or undone
    (:func:`~cutpoint.folders.recover_swap`), and the folder is locked for the run.

    Returns:
        The file written: ``out`` (mp4), or the timeline.

    Raises:
        FileNotFoundError: If the folder has no .mp4 clips.
        FolderBusyError: If another run is using ``clips_dir``.
        ValueError: If ``audio_transition`` does not go with ``transition``, or
            ``output_format`` is unknown.
    """
    join = join or JoinOptions()
    _check_join(join)
    audio = join.audio_transition or default_audio_transition(join.transition)
    if join.joins is not None and join.transition == "cut":
        audio = "crossfade"  # what a Fade join uses; the Cut joins cut the audio whatever this is
    join = replace(join, audio_transition=audio)
    # one run at a time: another would remove a run's staging folder
    with folders.swap_lock(clips_dir):
        folders.recover_swap(clips_dir)  # leftovers of a hard-killed clips / extend, before listing
        if out is None:  # clips -> final.mp4, clips_vertical -> final_vertical.mp4
            name = clips_dir.resolve().name
            stem = "final" + name[5:] if name.lower().startswith("clips") else f"final_{name}"
            out = clips_dir.resolve().parent / f"{stem}.mp4"
        out = out.resolve()
        files = list_clips(clips_dir, exclude={out})
        if not files:
            raise FileNotFoundError(f"No .mp4 clips in {clips_dir}")
        if join.output_format != "mp4":
            return _write_timeline(clips_dir, files, out, join)
        return _write_mp4(clips_dir, files, out, join)


def _write_mp4(clips_dir: Path, files: list[Path], out: Path, join: JoinOptions) -> Path:
    """Join ``files`` of ``clips_dir`` (locked) into ``out`` as ``join`` says (its
    ``audio_transition`` decided: ``cut`` or ``crossfade``), and write ``<out>.srt``; the mp4
    output of :func:`assemble`."""
    kinds = hard_cuts(
        clips_dir, files, join.transition, join_kinds(files, join.transition, join.joins)
    )
    # A run that fails before writing anything leaves no empty output folder behind.
    with folders.output_dir(out.parent):
        infos = [probe(f) for f in files]
        _warn_mixed_rates(files, infos, timeline=False)
        mode = join.transition
        if join.audio_transition != default_audio_transition(join.transition):
            mode += f", audio {join.audio_transition}"
        logger.info(
            "Assembling %d clips (%s): %s", len(files), mode, ", ".join(f.name for f in files)
        )

        limit = join.loudnorm or join.compress_peaks != "off"
        # Written to a temporary name: final.mp4 only appears once complete, then recorded
        with _naming(out, clips_dir), written.recorded_output(out, by="assemble") as part:
            # inside the final's context: a stalled measurement shares its one retry
            peaks = peak_filters(clips_dir, files, infos, join.compress_peaks)
            # never over a file of that name: the project folder holds the user's files too
            staged = limit or join.captions
            stage = folders.new_temp(out.parent, f".{out.stem}", ".stage.mp4") if staged else part
            try:
                used_fade = _join(files, infos, clips_dir, stage, join, peaks=peaks, kinds=kinds)
                captions = _captions(clips_dir, files, infos, used_fade) if join.captions else None
                if limit:
                    lufs, tp = normalize_with_ceiling(stage, out, captions, part, join.loudnorm)
                    logger.info("Final audio: %.1f LUFS integrated, true peak %+.2f dBTP", lufs, tp)
                elif join.captions:
                    post_process(stage, out, False, captions, dst=part)
            finally:
                if stage != part:
                    stage.unlink(missing_ok=True)

    duration = probe(out).duration
    logger.info("Wrote %s (%.2fs)", out, duration)
    _warn_earlier(out, "mp4")
    srt_path = srt.write_final_srt(clips_dir, files, infos, used_fade, out)
    _report_joins(files, join.joins, used_fade)
    jsonout.output("format", "mp4")
    jsonout.output("final", out)
    jsonout.output("srt", srt_path)
    jsonout.output("duration", round(duration, 3))
    jsonout.output("clip_count", len(files))
    return out


def _captions(
    clips_dir: Path, files: list[Path], infos: list[MediaInfo], fade: float | list[float]
) -> list[srt.Cue]:
    """The burned-in captions of the video joined from ``files`` (crossfade ``fade``): the
    subtitles of final.srt in 2-4 word chunks, never a new transcription. One ``--json``
    warning ``clips_without_captions`` names the clips that have none."""
    cues, missing, _ = srt.joined_cues(
        clips_dir, files, infos, fade, max_words=srt.CAPTION_MAX_WORDS
    )
    if missing:
        message = (
            f"No burned-in captions for {', '.join(missing)}: no subtitles (.srt) or cached "
            "transcript (run `cutpoint analyze` on its source, then export the clips again)"
        )
        jsonout.log_warn(
            "clips_without_captions", message, [clips_dir / m for m in missing], logger=logger
        )
    return cues


def _fps_text(fps: Fraction) -> str:
    """A frame rate as people say it: ``30``, ``29.97``, ``23.976`` (not ``30000/1001``)."""
    return f"{float(fps):.3f}".rstrip("0").rstrip(".")


def _warn_mixed_rates(files: list[Path], infos: list[MediaInfo], *, timeline: bool) -> None:
    """The WARNING and ``--json`` warning ``mixed_frame_rates`` when the clips are not all at
    one frame rate. Nothing changes: the final video (or the ``timeline``) is at the first
    clip's rate, as without the warning. ``files`` names the clips of another rate."""
    used = infos[0].fps
    counts: dict[Fraction, int] = {}
    for info in infos:
        counts[info.fps] = counts.get(info.fps, 0) + 1
    if len(counts) == 1:
        return
    found = ", ".join(
        f"{_fps_text(fps)} fps: {n} clip{'s' if n > 1 else ''}" for fps, n in counts.items()
    )
    other = [f for f, i in zip(files, infos, strict=True) if i.fps != used]
    what = (
        "the other clips are laid out by their length in seconds, rounded to whole frames of it"
        if timeline
        else "the other clips are converted to it"
    )
    message = (
        f"The clips have different frame rates ({found}); the {'timeline' if timeline else 'video'}"
        f" is at {_fps_text(used)} fps, the rate of the first clip, and {what}. Export the clips "
        f"again or leave out the {len(other)} clip{'s' if len(other) > 1 else ''} of another "
        "rate to avoid this"
    )
    jsonout.log_warn("mixed_frame_rates", message, other, logger=logger)


def _write_timeline(clips_dir: Path, files: list[Path], out: Path, join: JoinOptions) -> Path:
    """The ``join.output_format`` timeline (``fcpxml`` or ``otio``) of :func:`assemble`, and
    ``<out>.srt``: the clips are only probed, nothing is joined or encoded (``join``: its
    ``audio_transition`` decided)."""
    kind, transition, joins = join.output_format, join.transition, join.joins
    infos = [probe(f) for f in files]
    _warn_mixed_rates(files, infos, timeline=True)
    kinds = hard_cuts(clips_dir, files, transition, join_kinds(files, transition, joins))
    fade = join_fade(infos, transition, join.fade_dur, kinds)
    logger.info(
        "Writing the %s timeline of %d clips (%s): %s",
        kind,
        len(files),
        "mixed joins" if isinstance(fade, list) else "fade" if fade else "cut",
        ", ".join(f.name for f in files),
    )
    with folders.output_dir(out.parent):
        path = write_timeline(infos, out, kind, fade, audio_cut=join.audio_transition == "cut")
    duration = clip_offsets(infos, fade)[-1] + infos[-1].vduration  # as the timeline's length
    logger.info("Wrote %s (%.2fs, %d clips in %s)", path, duration, len(files), clips_dir)
    _warn_earlier(out, kind)
    srt_path = srt.write_final_srt(clips_dir, files, infos, fade, out)
    _report_joins(files, joins, fade)
    jsonout.output("format", kind)
    jsonout.output(kind, path)
    jsonout.output("srt", srt_path)
    jsonout.output("duration", round(duration, 3))
    jsonout.output("clip_count", len(files))
    return path


def _warn_earlier(out: Path, written: str) -> None:
    """WARNING for each of ``out``'s other formats (:data:`OUTPUT_FORMATS`) found next to it:
    an earlier run wrote it, so it may not match the ``written`` one."""
    for kind in OUTPUT_FORMATS:
        other = out.with_suffix(f".{kind}")
        if kind != written and other.is_file():
            message = f"{other} is from an earlier run and may not match {out.stem}"
            jsonout.log_warn("earlier_output", message, [other], logger=logger)


# ------------------------------------------------------- assembling without keeping the clips
TEMP_PREFIX = ".assemble-tmp-"  # temporary clips folder in the project: .assemble-tmp-<id>


def _run_lock(project: Path, name: str) -> Path:
    """What :func:`temporary_clips` locks (:func:`~cutpoint.folders.swap_lock`) for the
    whole run of the temporary folder ``name``: ``<project>/<name>.run``."""
    return project / f"{name}.run"


def _remove_temporary(project: Path, name: str) -> list[Path]:
    """Remove the temporary clips folder ``name`` of ``project``, its staging folder, its 360
    paths folder (``pano_paths/<name>``, ``pano_paths`` too once empty) and the lock file of its
    export. Returns the folders that could not be removed (one WARNING each)."""
    from cutpoint.pano.render import PATHS_DIR  # noqa: PLC0415

    tmp, pano = project / name, project / PATHS_DIR
    left = []
    for folder in (tmp, folders.staging_path(tmp), pano / name):
        if folder.exists():
            try:
                cache.retry_locked(partial(shutil.rmtree, folder), folder, "remove")
            except OSError as err:
                logger.warning("Cannot remove the temporary clips %s: %s", folder, err)
                left.append(folder)
    with contextlib.suppress(OSError):  # not empty: other paths stay
        pano.rmdir()
    if (lock := folders.lock_path(tmp)) is not None:  # left by a hard-killed export
        with contextlib.suppress(OSError):
            lock.unlink(missing_ok=True)
    return left


def _sweep_temporary(project: Path) -> None:
    """Remove what hard-killed runs (a Cancel in the UI included) left of their temporary
    clips in ``project``: each ``.assemble-tmp-<id>`` whose run lock (:func:`_run_lock`) can be
    taken, with its staging and 360 paths folders. A folder of a run still going is kept."""
    from cutpoint.pano.render import PATHS_DIR  # noqa: PLC0415

    if not project.is_dir():
        return
    names = set()
    for path in [*project.iterdir(), *(project / PATHS_DIR).glob(f"{TEMP_PREFIX}*")]:
        name = path.name.lstrip(".")
        if not name.startswith(TEMP_PREFIX[1:]):
            continue
        for suffix in (".run.cutpoint-lock", ".cutpoint-lock", ".cutpoint-tmp"):
            name = name.removesuffix(suffix)
        names.add("." + name)
    for name in sorted(names):
        try:
            with folders.swap_lock(_run_lock(project, name)):
                logger.info("Removing %s, left by an interrupted run", project / name)
                _remove_temporary(project, name)
        except FolderBusyError:
            continue  # another run is using it
        except OSError as err:  # best effort: never fails the run
            logger.warning("Could not check %s left by an earlier run: %s", project / name, err)
            continue


@contextmanager
def temporary_clips(project: Path) -> Iterator[Path]:
    """A new temporary clips folder ``<project>/.assemble-tmp-<id>`` (not created yet: export
    into it with ``export_clips(out_dir=..., temporary=True)``), removed on exit with all in it,
    its staging folder and its 360 paths folder, after success, a failure and Ctrl+C alike.

    The run holds a lock of its own (:func:`_run_lock`) until then, so a later run can tell a
    folder left by a hard kill from one in use, and first removes the ones left
    (:func:`_sweep_temporary`). ``project`` is created if missing and removed again on a failure
    while it is empty (:func:`~cutpoint.folders.output_dir`).

    ``--json`` warnings: ``temporary_clips`` after success; ``temporary_clips_left`` naming a
    folder that could not be removed (still open in another program), also after a failure.
    """
    tmp = project / f"{TEMP_PREFIX}{uuid.uuid4().hex[:12]}"
    with folders.output_dir(project), folders.swap_lock(_run_lock(project, tmp.name)):
        _sweep_temporary(project)
        try:
            yield tmp
        except BaseException:
            _warn_left(_remove_temporary(project, tmp.name))
            raise
        if left := _remove_temporary(project, tmp.name):
            _warn_left(left)
        else:
            message = (
                "The clips were temporary and are removed; to keep clips, export them with "
                "`cutpoint clips` and assemble the clips folder"
            )
            logger.info("%s", message)
            jsonout.warn("temporary_clips", message)


def _warn_left(left: list[Path]) -> None:
    """The ``--json`` warning ``temporary_clips_left`` for the folders ``left``, if any."""
    if left:
        message = f"Could not remove the temporary clips {', '.join(map(str, left))}; delete them"
        jsonout.warn("temporary_clips_left", message, left)


def assemble_project(
    project: Path,
    out: Path | None = None,
    *,
    selection: Selection | None = None,
    export: ExportOptions | None = None,
    join: JoinOptions | None = None,
    force: bool = False,
    sequence_joins: list[dict[str, str]] | None = None,
) -> Path:
    """Export the moments of ``project`` and assemble them (``cutpoint assemble <project>``).

    ``selection`` and ``export``: the moments and export options of
    :func:`~cutpoint.clips.export_clips` (its ``vertical``, ``audio_fade`` and
    ``compress_peaks`` are baked into the clips; ``join`` gives the join the same ones, as in
    ``cutpoint edit``). ``join``: :func:`assemble`'s options. None: the defaults.
    ``sequence_joins``: a sequence's saved joins (:func:`sequence_joins`), set on the exported
    clips when ``join`` has no ``joins`` of its own.

    ``mp4``: the clips are exported into :func:`temporary_clips` and removed after the join, so
    the project keeps only ``out`` (default ``<project>/final.mp4``, ``final_vertical.mp4``
    with ``vertical``) and its .srt; a clips folder is never touched, and ``force`` must be
    False. The free space is checked before the export (``export_clips(temporary=True)``).
    ``fcpxml`` / ``otio``: the timeline references the clips, so they are kept in the clips
    folder ``cutpoint clips`` uses (``force`` as ``clips --force``) and the timeline is written
    as ``assemble <clips_dir> --format`` writes it.

    Returns:
        The file written: the final video or the timeline.

    Raises:
        ValueError: If ``audio_transition`` does not go with ``transition``, the format is
            unknown, ``force`` is given with ``mp4``, or the drive has too little free space;
            and as :func:`~cutpoint.clips.export_clips` and :func:`assemble` raise.
    """
    export, join = export or ExportOptions(), join or JoinOptions()
    _check_join(join)
    if join.output_format != "mp4":  # baked into the kept clips; the timeline uses them as they are
        clips_dir = export_clips(project, selection=selection, options=export, force=force)
        return assemble(clips_dir, out, join=_with_joins(join, clips_dir, sequence_joins))
    if force:
        raise jsonout.ArgumentError(
            "--force replaces kept clips; assembling a project into an mp4 keeps none"
        )
    out = out or project / (FINAL_VERTICAL if export.vertical else FINAL_VIDEO)
    with temporary_clips(project) as tmp:
        export_clips(project, selection=selection, options=export, out_dir=tmp, temporary=True)
        return assemble(tmp, out, join=_with_joins(join, tmp, sequence_joins))


def sequence_joins(clips_dir: Path, joins: list[dict[str, str]]) -> list[dict[str, str]]:
    """A sequence's saved ``joins`` (``ui/review.json``: clip ids ``a`` then ``b`` and a
    ``transition``) as :func:`read_joins` entries for the clips in ``clips_dir``, through its
    manifest's ids; only pairs next to each other, as ``cutpoint ui``'s assemble passes them."""
    files = clip_files(clips_dir)
    ids = {name: e.get("id") for name, e in manifest_entries(clips_dir, files).items()}
    chosen: dict[tuple[str | None, str | None], str] = {
        (j["a"], j["b"]): j["transition"] for j in joins
    }
    return [
        {"from": x.name, "to": y.name, "transition": chosen[pair]}
        for x, y in pairwise(files)
        if (pair := (ids.get(x.name), ids.get(y.name))) in chosen
    ]


def _with_joins(
    join: JoinOptions, clips_dir: Path, saved: list[dict[str, str]] | None
) -> JoinOptions:
    """``join`` with the ``saved`` joins (:func:`sequence_joins`) of the clips in ``clips_dir``
    when it has none of its own and any pair is in the clips."""
    if join.joins is not None or not saved:
        return join
    return replace(join, joins=sequence_joins(clips_dir, saved) or None)
