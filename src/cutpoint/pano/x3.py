"""Insta360 X3 clip discovery, pairing and trailer metadata.

File naming (one recording = one *clip*, numbered ``NNN``)::

    VID_YYYYMMDD_HHMMSS_00_NNN.insv   lens 1 (5.7K mode: 2880x2880; 4K mode: both
                                      lenses side by side, 3840x1920); holds the
                                      Insta360 trailer (IMU, exposure, calibration)
    VID_YYYYMMDD_HHMMSS_10_NNN.insv   lens 2 (5.7K mode only; no trailer)
    LRV_YYYYMMDD_HHMMSS_11_NNN.lrv    1024x512 dual-fisheye proxy (5.7K mode)
    LRV_YYYYMMDD_HHMMSS_01_NNN.lrv    1024x512 dual-fisheye proxy (4K mode)

The ``.lrv`` is frame-exact with both ``.insv`` files (``_00_`` has one extra
trailing frame), and its left half is the ``_00_`` lens. The toolkit uses the
``.lrv`` as the *source identity* of a clip (analysis audio, transcript,
highlights, manifests); the ``.insv`` files are only read for the IMU (trailer,
cheap) and for rendering.

The camera's clip number repeats (a formatted card, a second camera, merged days). A
clip's id is its number, or ``YYYYMMDD_HHMMSS_NNN`` when another recording of the scan or
project has that number (:func:`assign_ids`). Two cameras started together can even share
the date, time and number; their recordings are told apart by their folders
(``YYYYMMDD_HHMMSS_NNN_<folder tag>``, :func:`recording_tags`).

On the user's mount the ``_00_`` lens looks at the sky and ``_10_`` down at the
rider, so the lens seam lies on the horizon (see ``docs/insta360-sdk.md``).
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from cutpoint import cache
from cutpoint.insta360 import parse_name
from cutpoint.utils import ascii_slug

logger = logging.getLogger(__name__)

META_VERSION = 1


@dataclass
class X3Clip:
    """One X3 recording and the files that belong to it.

    Attributes:
        clip_id: The clip number (``"035"``), or ``YYYYMMDD_HHMMSS_NNN`` when another
            recording has that number, with ``_<folder tag>`` when another camera's
            recording also has that date and time (:func:`assign_ids`).
        start_local: Wall-clock start from the file name (camera clock, local).
        mode: ``"5.7k"`` (two 2880x2880 lens files) or ``"4k"`` (one 3840x1920 file).
        lrv: The proxy (source identity for analysis and clips), or None.
        insv: ``[_00_, _10_]`` in 5.7K mode, ``[_00_]`` in 4K mode.
        width, height: Size of each ``.insv`` video stream.
        fps: Frame rate (30000/1001 on the X3).
        frames: Frame count of the proxy (= ``_10_``; ``_00_`` has one more).
        duration: Proxy duration (s).
        bytes_insv: Total ``.insv`` size.
        rival_tags: Folder tags (without ``_``) of the other cameras' recordings that share
            this one's date, time and number (:func:`assign_ids`); not saved, set on load.
    """

    clip_id: str
    start_local: str
    mode: str
    lrv: str | None
    insv: list[str]
    width: int = 0
    height: int = 0
    fps: float = 30000 / 1001
    frames: int = 0
    duration: float = 0.0
    bytes_insv: int = 0
    meta: dict[str, Any] = field(default_factory=dict)
    rival_tags: list[str] = field(default_factory=list)

    @property
    def number(self) -> str:
        """The camera's three-digit clip number (``"035"``): not unique across recordings."""
        f = parse_name(self.insv[0]) if self.insv else None
        return f["num"] if f else self.clip_id[-3:]

    @property
    def recording_id(self) -> str:
        """``YYYYMMDD_HHMMSS_NNN`` (the clip id when not parseable): unique per recording of
        one camera; two cameras started together can share it (:func:`recording_tags`)."""
        f = parse_name(self.insv[0]) if self.insv else None
        return clip_key(f["date"], f["time"], f["num"]) if f else self.clip_id

    @property
    def folder_tag(self) -> str:
        """``_<tag>`` the clip id adds to :attr:`recording_id` (:func:`recording_tags`), or
        ``""`` for a recording no other camera's shares."""
        rec = self.recording_id
        return self.clip_id[len(rec) :] if self.clip_id.startswith(rec + "_") else ""

    @property
    def source(self) -> str:
        """Path used as the clip's source identity (the ``.lrv``, else ``_00_``)."""
        return self.lrv or self.insv[0]

    def to_json(self) -> dict[str, Any]:
        """JSON form for ``pano.json``."""
        return {k: v for k, v in asdict(self).items() if k != "rival_tags"}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> X3Clip:
        """Inverse of :meth:`to_json`."""
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


FFPROBE_INVALID_DATA = "Invalid data found when processing input"  # ffprobe's answer for it


def probe_video_stream(path: Path) -> dict[str, Any]:
    """First video stream's width, height, nb_frames, avg_frame_rate and duration.

    ffprobe reads the staged copy if there is one; ``{}`` if it fails.
    """
    s = probe_video_stream_or_none(path)
    return {} if s is None else s


def probe_video_stream_or_none(path: Path) -> dict[str, Any] | None:
    """:func:`probe_video_stream`, but ``None`` when ffprobe gave no answer about the file
    (it could not start, timed out, failed otherwise or printed no streams list); ``{}`` only
    when it read the file and found no video stream or answered that its data is invalid."""
    from cutpoint.errors import FFmpegError  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import ffprobe_json  # noqa: PLC0415

    try:
        data = ffprobe_json(
            path,
            streams="V:0",
            entries="stream=width,height,nb_frames,avg_frame_rate,duration",
            timeout=120,
        )
    except (OSError, FFmpegError) as err:
        logger.debug("ffprobe %s failed: %s", path, err)
        return {} if FFPROBE_INVALID_DATA in str(err) else None
    if "streams" not in data:  # exit 0 but no answer (empty output)
        return None
    return (data["streams"] or [{}])[0]


def _rate(s: str | None) -> float:
    try:
        a, b = (s or "0/1").split("/")
        return float(a) / float(b) if float(b) else 0.0
    except ValueError:
        return 0.0


def read_trailer_meta(insv00: Path) -> dict[str, Any]:
    """Camera, firmware and factory lens calibration from the ``_00_`` trailer.

    ``offset`` is Insta360's calibration string as numbers: lens count, then
    per lens (image-circle radius?, cx, cy, yaw, pitch, roll) in the
    ``sensor`` space (11904x5952 on the X3), then the sensor size. The exact
    model is undocumented (research doc section 1.2); it is recorded for a
    future calibrated stitch and not used by the ffmpeg renderer. The camera's serial
    number is not read: project folders get shared.
    """
    import telemetry_parser as tp  # noqa: PLC0415

    parser = tp.Parser(str(insv00))  # pyright: ignore[reportAttributeAccessIssue]  # stub gap
    groups = parser.telemetry()
    md = (groups[0].get("Default") or {}).get("Metadata") or {} if groups else {}
    off = md.get("offset") or []
    lenses = []
    if off and int(off[0]) == 2 and len(off) >= 15:
        for i in range(2):
            r, cx, cy, yaw, pitch, roll = off[1 + 6 * i : 7 + 6 * i]
            lenses.append(
                {"radius": r, "cx": cx, "cy": cy, "yaw": yaw, "pitch": pitch, "roll": roll}
            )
    return {
        "camera": f"{parser.camera} {parser.model}".strip(),
        "firmware": md.get("fw_version"),
        "calibration": {
            "raw": off,
            "lenses": lenses,
            "sensor": off[13:15] if len(off) >= 15 else None,
            "window_crop": md.get("window_crop_info"),
        },
        "rolling_shutter_ms": md.get("rolling_shutter_time"),
        "dimension": md.get("dimension"),
    }


def clip_key(date: str, hms: str, num: str) -> str:
    """A recording's long id: ``YYYYMMDD_HHMMSS_NNN``."""
    return f"{date}_{hms}_{num}"


def _folder(clip: X3Clip) -> PurePosixPath:
    """The folder of ``clip``'s ``_00_`` lens file (forward slashes)."""
    return PurePosixPath(clip.insv[0].replace("\\", "/")).parent


def _folder_tags(folders: list[PurePosixPath]) -> dict[PurePosixPath, str]:
    """``_<tag>`` per folder: the nearest folder name (going up) in which all of them differ,
    slugged, else a short hash of the whole path (case-folded)."""
    for depth in range(1, max(len(f.parts) for f in folders) + 1):
        names = [
            ascii_slug(f.parts[-depth], 16, "") if len(f.parts) >= depth else "" for f in folders
        ]
        if all(names) and len(set(names)) == len(names):
            return {f: f"_{n}" for f, n in zip(folders, names, strict=True)}
    return {f: "_" + hashlib.sha1(str(f).lower().encode("utf-8")).hexdigest()[:8] for f in folders}


def _same_recordings(group: list[X3Clip]) -> list[list[X3Clip]]:
    """``group`` (one date, time and number) split into recordings: two clips are one when
    their ``.insv`` size and frame count match (one recording scanned at two paths, such as
    another drive letter or a copy; a frame count of 0, a failed probe, matches any) or their
    folders match case-folded."""
    parent = list(range(len(group)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i, a in enumerate(group):
        for j in range(i):
            b = group[j]
            same_content = (  # a failed probe of one copy leaves its frames at 0
                a.bytes_insv
                and a.bytes_insv == b.bytes_insv
                and (a.frames == b.frames or not (a.frames and b.frames))
            )
            if same_content or _folder(a).as_posix().lower() == _folder(b).as_posix().lower():
                parent[root(i)] = root(j)
    parts: dict[int, list[X3Clip]] = {}
    for i, c in enumerate(group):
        parts.setdefault(root(i), []).append(c)
    return list(parts.values())


def recording_tags(clips: Iterable[X3Clip]) -> dict[int, str]:
    """``{id(clip): "_<tag>"}`` of the clips whose date, time and clip number another
    recording has too (two cameras started together, with their cards on the same count;
    :func:`_same_recordings`); the tag comes from each recording's first folder
    (:func:`_folder_tags`), so it stays the same on every run. Other clips are not in it."""
    by_rec: dict[str, list[X3Clip]] = {}
    for c in clips:
        if c.insv and parse_name(c.insv[0]) is not None:
            by_rec.setdefault(c.recording_id, []).append(c)
    tags: dict[int, str] = {}
    for group in by_rec.values():
        recordings = _same_recordings(group)
        if len(recordings) < 2:
            continue
        first = [min((_folder(c) for c in r), key=str) for r in recordings]
        names = _folder_tags(sorted(first, key=str))
        for r, f in zip(recordings, first, strict=True):
            tags.update((id(c), names[f]) for c in r)
    return tags


def assign_ids(clips: list[X3Clip]) -> None:
    """Set the ids of ``clips`` (one project): the clip number, or ``YYYYMMDD_HHMMSS_NNN``
    when another recording among them has that number, with its folder tag when another
    camera's recording has that date and time too (:func:`recording_tags`). A clip without
    an X3 name keeps its id."""
    tags = recording_tags(clips)
    shared = Counter(
        n for n, _ in {(c.number, c.recording_id + tags.get(id(c), "")) for c in clips}
    )
    by_rec: dict[str, set[str]] = {}
    recs = {id(c): c.recording_id for c in clips}
    for c in clips:
        if id(c) in tags:
            by_rec.setdefault(recs[id(c)], set()).add(tags[id(c)][1:])
    for c in clips:
        mine = tags.get(id(c))
        c.rival_tags = sorted(by_rec[recs[id(c)]] - {mine[1:]}) if mine else []
        if c.insv and parse_name(c.insv[0]) is not None:
            long_id = recs[id(c)] + tags.get(id(c), "")
            c.clip_id = long_id if shared[c.number] > 1 else c.number


def group_files(paths: Iterable[Path]) -> dict[str, dict[str, Any]]:
    """X3 files by clip id (as :func:`assign_ids`, over ``paths``): ``date``, ``time``, ``num`` and, if found,
    ``lens00``, ``lens10``, ``lrv``.

    Pure (names only); paths whose name does not match ``cutpoint.insta360.NAME_RE`` are
    ignored. A clip is usable for 360 analysis when it has both ``lens00`` and ``lrv``.
    Files pair by date, time and number, so two recordings with one number stay apart.
    """
    groups: dict[str, dict[str, Any]] = {}
    for p in paths:
        f = parse_name(p.name)
        if f is None:
            continue
        g = groups.setdefault(
            clip_key(f["date"], f["time"], f["num"]),
            {"date": f["date"], "time": f["time"], "num": f["num"]},
        )
        if f["ext"] == "lrv":
            g["lrv"] = p
        else:
            g[f"lens{f['lens']}"] = p
    shared = Counter(g["num"] for g in groups.values())
    return {k if shared[g["num"]] > 1 else g["num"]: g for k, g in sorted(groups.items())}


def duplicate_numbers(clips: Iterable[X3Clip]) -> dict[str, list[str]]:
    """Clip numbers that recordings of more than one date and time have:
    ``{number: [recording ids]}`` (with their folder tags, :func:`recording_tags`). Recordings
    that only share their date and time as well are :func:`same_stamp`'s."""
    clips = list(clips)
    tags = recording_tags(clips)
    ids: dict[str, set[str]] = {}
    stamps: dict[str, set[str]] = {}
    for c in clips:
        ids.setdefault(c.number, set()).add(c.recording_id + tags.get(id(c), ""))
        stamps.setdefault(c.number, set()).add(c.recording_id)
    return {n: sorted(v) for n, v in sorted(ids.items()) if len(stamps[n]) > 1}


def same_stamp(clips: Iterable[X3Clip]) -> dict[str, list[str]]:
    """Recordings with the same date, time and clip number (two cameras started together,
    :func:`recording_tags`): ``{YYYYMMDD_HHMMSS_NNN: [their ids with folder tags]}``."""
    clips = list(clips)
    tags = recording_tags(clips)
    ids: dict[str, set[str]] = {}
    for c in clips:
        if id(c) in tags:
            ids.setdefault(c.recording_id, set()).add(c.recording_id + tags[id(c)])
    return {r: sorted(v) for r, v in sorted(ids.items())}


def select(clips: list[X3Clip], wanted: Iterable[str], option: str) -> list[X3Clip]:
    """The clips of ``wanted`` (in ``clips`` order): clip ids, ``YYYYMMDD_HHMMSS_NNN`` ids
    (with the folder tag when two cameras' recordings share one, :func:`recording_tags`),
    or clip numbers that one recording has. Unknown names select nothing.

    Raises:
        cutpoint.jsonout.ArgumentError: For a number, or an id without its folder tag, more
            than one recording uses.
    """
    from cutpoint.jsonout import ArgumentError  # noqa: PLC0415

    tags = recording_tags(clips)
    long_id = {id(c): c.recording_id + tags.get(id(c), "") for c in clips}
    picked: set[int] = set()
    for w in wanted:
        hits = [c for c in clips if w in (c.clip_id, long_id[id(c)])]
        hits = hits or [c for c in clips if w == c.recording_id]
        hits = hits or [c for c in clips if c.number == w]
        ids = sorted({long_id[id(c)] for c in hits})
        if len(ids) > 1:
            what = "date, time and clip number" if w == hits[0].recording_id else "clip number"
            raise ArgumentError(
                f"{option} {w}: more than one recording has {what} {w}; "
                f"name one by its id: {', '.join(ids)}"
            )
        picked |= {id(c) for c in hits}
    return [c for c in clips if id(c) in picked]


def scan(folder: Path, with_meta: bool = True) -> list[X3Clip]:
    """Discover the X3 clips in ``folder`` (read-only), paired and probed.

    Args:
        folder: Folder with ``.insv`` / ``.lrv`` files (e.g. ``/media/x3/360`` or
            ``D:\\Videos\\360``).
        with_meta: Also read the trailer metadata (camera, calibration).

    Returns:
        Clips ordered by start time, with ids as :func:`assign_ids` gives over the folder.

    Raises:
        FileNotFoundError: If the folder does not exist or holds no X3 files.
    """
    from cutpoint.config import remap_source  # noqa: PLC0415

    # A folder that is still there is read as it is; a moved one through its remap, with
    # the original paths recorded.
    io_folder = folder if os.path.isdir(folder) else remap_source(folder)  # noqa: PTH112 - OSError is missing
    if not io_folder.is_dir():
        raise FileNotFoundError(f"Not a folder: {folder}")
    files = sorted(io_folder.iterdir())
    if io_folder != folder:
        kept = []
        for p in files:
            if remap_source(folder / p.name) == folder / p.name:  # source_remap_exclude
                logger.warning(
                    "Skipping %s: in source_remap_exclude and missing at its original path",
                    folder / p.name,
                )
                continue
            kept.append(p)
        files = kept
    groups = group_files(files)
    if not groups:
        raise FileNotFoundError(f"No Insta360 .insv/.lrv files in {folder}")
    clips = []
    for key, g in groups.items():
        insv = [g[k] for k in ("lens00", "lens10") if k in g]
        if "lens00" not in g:
            logger.warning(
                "clip %s: no _00_.insv (only %s); skipped",
                key,
                ", ".join(p.name for p in insv) or "a proxy",
            )
            continue
        start = datetime.strptime(g["date"] + g["time"], "%Y%m%d%H%M%S")
        cached = _cached_probe(g, insv)
        clip = X3Clip(
            clip_id=key,
            start_local=start.isoformat(),
            mode="5.7k" if "lens10" in g else "4k",
            lrv=str(folder / g["lrv"].name) if "lrv" in g else None,
            insv=[str(folder / p.name) for p in insv],
            **cached,
        )
        if with_meta:
            mpath = cache.source_dir(Path(clip.source)) / f"x3-meta-v{META_VERSION}.json"
            meta = cache.load_json(mpath)
            # a failed read is never cached (an older file may hold one): retry next run
            if not isinstance(meta, dict) or "error" in meta:
                try:
                    meta = read_trailer_meta(insv[0])
                except Exception as err:  # noqa: BLE001 - Rust parser raises plain Exception
                    logger.warning("clip %s: trailer unreadable (%s)", key, err)
                    meta = {"error": str(err)}
                else:
                    cache.save_json(mpath, meta)
            clip.meta = meta
        clips.append(clip)
    return clips


def _cached_probe(g: dict[str, Any], insv: list[Path]) -> dict[str, Any]:
    """Width/height/frames/duration (ffprobe), cached per clip."""
    key_path = g.get("lrv") or insv[0]
    path = cache.source_dir(key_path) / f"x3-probe-v{META_VERSION}.json"
    hit = cache.load_json(path)
    if hit is not None:
        return hit
    t0 = time.perf_counter()
    vs = probe_video_stream(insv[0])
    ps = probe_video_stream(g["lrv"]) if "lrv" in g else vs
    out = {
        "width": int(vs.get("width") or 0),
        "height": int(vs.get("height") or 0),
        "fps": _rate(ps.get("avg_frame_rate")) or 30000 / 1001,
        "frames": int(ps.get("nb_frames") or 0),
        "duration": float(ps.get("duration") or 0.0),
        "bytes_insv": sum(p.stat().st_size for p in insv),
    }
    if not vs or not ps:
        return out  # ffprobe failed: do not cache zeros, retry next run
    cache.save_json(path, out)
    logger.debug("probe %s in %.1fs", key_path, time.perf_counter() - t0)
    return out
