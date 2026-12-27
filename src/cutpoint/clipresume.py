"""Finished clips of an interrupted ``clips`` or ``extend`` export, taken over by the next run.

A staged export (:func:`cutpoint.folders.staged_dir`) writes ``resume.json`` into its staging
folder after each finished clip: per clip file name the :func:`clip_key` of what it rendered,
its size and stamp (:func:`cutpoint.folders.set_stamp`), its read-error record, its manifest
``sound`` (null for a clip without one; a flat clip's record without the key, of an earlier
version, is encoded again) and, for a 360 clip, its manifest ``pano`` record. When the run
fails, is cancelled or is killed hard, the staging folder is kept as the hidden ``.<folder>.cutpoint-resume`` next to the clips folder
(:func:`cutpoint.folders.resume_path`). The next export into that folder moves the clips whose
name and key match its own plan, and whose size and time are as recorded, into its staging
folder and encodes only the rest; the resume folder is then removed, so a run with another plan deletes it. The key of a 360 clip
(:func:`pano_key`) needs its camera path, so it is compared when the clip's turn comes
(:meth:`ClipResume.export_pano`). Clips with a read_error record (trimmed, or complete with
ffmpeg read-error messages) are taken over only after a complete export whose swap was refused
(``complete``, :func:`cutpoint.folders.swap_in`); an interrupted run tries them again. In place,
``extend`` plans a listed clip that is missing from the folder again if ``clips`` names it
(:func:`cutpoint.folders.resumed_names`). Nothing in the resume folder is ever visible in the
clips folder itself.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Collection
from contextlib import suppress
from pathlib import Path
from typing import Any

from cutpoint import __version__, cache, folders, jsonout, sound, stage
from cutpoint.config import remap_source
from cutpoint.encode import Grade, Lut, OutputFormat
from cutpoint.utils import file_stamp

logger = logging.getLogger(__name__)

# 2: clips finished before the longer copy of an audio track was chosen are encoded again (#1889)
# 3: 360 clips finished with the first audio track only are encoded again (#1931)
# 4: clips of a .ts or .mpg placed early beside a left-out audio track are encoded again (#1968)
VERSION = 4


def clip_key(
    src: Path,
    start: float,
    end: float,
    fmt: OutputFormat,
    vertical: bool,
    crop: Any,
    audio_fade: float,
    peak: str,
    grade: Grade | None,
) -> str:
    """Identity of one clip render (the arguments of
    :func:`~cutpoint.encode.export_clip_checked`, the size and modification time of the source
    and of a LUT file, and the Cutpoint version; of a source read through a stream copy, how its
    sound files place the sound after a join, :data:`cutpoint.sound.JOINS`, #2185): an earlier
    clip with the same key renders exactly like the new one."""
    joins = {"joins": sound.JOINS} if stage.timeline_copy(str(remap_source(src))) else {}
    return cache.params_hash(
        {
            **joins,
            "version": __version__,
            "src": str(src),
            "stamp": _stamp(src),
            "lut_stamp": _stamp(grade.path) if isinstance(grade, Lut) else None,
            "start": round(float(start), 3),
            "end": round(float(end), 3),
            "format": [fmt.width, fmt.height, fmt.rate, bool(vertical)],
            "crop": None if crop is None else str(crop),
            "audio_fade": float(audio_fade),
            "peak": peak,
            "grade": grade.to_json() if grade is not None else None,
        },
        length=16,
    )


def _stamp(path: Path) -> list[int] | None:
    """``[size, mtime_ns]`` of ``path``, or None when it cannot be stat-ed."""
    stamp = file_stamp(path)
    return None if stamp is None else [stamp[1], stamp[0]]


def pano_key(
    base: str, pano: Any, clip: Any, path: dict[str, Any], start: float, end: float, mode: Any
) -> str | None:
    """Identity of one 360 render: the :func:`clip_key` ``base`` and what else shapes it: the
    camera path, the source :meth:`~cutpoint.pano.render.PanoExporter.export` picks for the
    recorded ``mode``, the files it reads (size and modification time) and the render settings.
    None when no source is available."""
    from cutpoint.insta360 import imu_source  # noqa: PLC0415
    from cutpoint.pano import project as P  # noqa: PLC0415

    for m in pano._modes(mode):
        try:
            src = P.resolve_source(clip, m)
            break
        except (FileNotFoundError, ValueError):
            continue
    else:
        return None
    files = [str(remap_source(f)) for f in (*src.inputs, clip.source)]
    files.append(str(imu_source(clip.source)))
    return cache.params_hash(
        {
            "base": base,
            "span": [float(start), float(end)],
            "path": path,
            "source": [src.mode, src.projection, src.levelled],
            "flowstate": P.source_flowstate(src.mode, src.inputs),
            "files": [[f, _stamp(Path(f))] for f in files],
            "clip": [clip.clip_id, clip.fps, clip.frames],
            "cmd_every": int(pano.cmd_every or P.cmd_every()),
            "settings": [P.level_settings(), P.imu_offset_s(), P.equirect_yaw_offset()],
        },
        length=16,
    )


class _TakenOver(Exception):
    """Leaves the 360 exporter before the render: the finished clip is there already."""


class ClipResume:
    """``resume.json`` of one staged export, and the clips taken over from the last one.

    Args:
        dst: The clips folder exported into.
        work: Its staging folder.
        command: ``clips`` or ``extend`` (recorded only).
        keys: :func:`clip_key` per clip file name of this run's plan.
        pano: The names of its 360 clips.
    """

    def __init__(
        self,
        dst: Path,
        work: Path,
        command: str,
        keys: dict[str, str],
        pano: Collection[str] = (),
    ) -> None:
        self.path = work / folders.RESUME_FILE
        self.keys = keys
        self.pano = pano
        self._lock = threading.Lock()  # export_workers finish clips in threads
        self.data: dict[str, Any] = {
            "version": VERSION,
            "generator": f"cutpoint {__version__}",
            "command": command,
            "clips": {},
        }
        self.taken: dict[str, dict[str, Any] | None] = {}  # clips taken over: read error
        self.sound: dict[str, str] = {}  # the manifest "sound" of those that have one (#2079)
        self._held: dict[str, dict[str, Any]] = {}  # 360 clips whose key is not compared yet
        self._take_over(dst, work)

    def _take_over(self, dst: Path, work: Path) -> None:
        folder = folders.resume_path(dst)
        if not folder.is_dir():
            return
        rec = cache.load_json(folder / folders.RESUME_FILE)
        done = rec.get("clips") if isinstance(rec, dict) and rec.get("version") == VERSION else {}
        # a complete export: its read errors are not tried again
        complete = isinstance(rec, dict) and rec.get("complete") is True
        found: dict[str, dict[str, Any]] = {}
        for name, key in self.keys.items():
            c = done.get(name) if isinstance(done, dict) else None
            f = folder / name
            # the clip as it was recorded finished: a partial one is never listed
            if not (isinstance(c, dict) and f.is_file()):
                continue
            if not isinstance(c.get("pano"), dict) if name in self.pano else c.get("key") != key:
                continue
            read_error = c.get("read_error")
            if read_error and not complete:
                continue
            # recorded before the manifest told a clip's sound (#2079); a 360 clip's is taken
            # as recorded (None from a version whose 360 clips had none)
            if "sound" not in c and name not in self.pano:
                continue
            # as recorded when it was finished (size and time): else not provably Cutpoint's
            try:
                if folders._own(folders.entry_stamp(f), c.get("stamp")):
                    found[name] = c
            except OSError as err:
                logger.debug("Not taking over %s: %s", f, err)
        self.data["clips"].update(found)
        if found:
            # before the moves: recover_swap finishes them after a hard kill
            cache.save_json(self.path, self.data)
        for name, c in found.items():
            try:
                (folder / name).replace(work / name)
            except OSError as err:  # locked (Windows): exported again
                logger.debug("Not taking over %s: %s", folder / name, err)
                del self.data["clips"][name]
                continue
            if name in self.pano:
                self._held[name] = c
            else:
                self.taken[name] = c.get("read_error")
                if isinstance(c.get("sound"), str):
                    self.sound[name] = c["sound"]
        if len(self.data["clips"]) < len(found):
            cache.save_json(self.path, self.data)
        if self.taken:
            logger.info(
                "Took over %d finished clip(s) of an interrupted run from %s; exporting the "
                "other %d",
                len(self.taken),
                folder,
                len(self.keys) - len(self.taken),
            )
        elif done and not self._held:
            logger.info("Removing %s: its clips are not part of this run", folder)
        with suppress(OSError):  # first: left, it would bring back a clip deleted later
            (folder / folders.RESUME_FILE).unlink(missing_ok=True)
        try:
            folders._remove_leftover(
                folder, f"the finished clips of an interrupted export into {dst}"
            )
        except OSError as err:  # still open (a player, a virus scanner)
            logger.warning("Could not remove %s (%s); the next run removes it", folder, err)

    def export_pano(
        self, pano: Any, source: str, start: float, end: float, out: Path, **kw: Any
    ) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
        """:meth:`~cutpoint.pano.render.PanoExporter.export` of ``pano``, unless the clip with
        the same :func:`pano_key` was taken over: then its records, without a render."""
        name = out.name

        def path_for(clip: Any, *args: Any) -> tuple[dict[str, Any], Path]:
            del pano.path_for  # the exporter's own again
            path, file = pano.path_for(clip, *args)
            key = pano_key(self.keys[name], pano, clip, path, start, end, kw.get("source_mode"))
            held = self._held.pop(name, None)
            if held is not None and key is not None and held.get("key") == key:
                self.keys[name] = key
                self.taken[name] = held.get("read_error")
                if isinstance(held.get("sound"), str):
                    self.sound[name] = held["sound"]
                raise _TakenOver
            if held is not None:
                del self.data["clips"][name]
                cache.save_json(self.path, self.data)
            if key is None:
                del self.keys[name]
            else:
                self.keys[name] = key
            return path, file

        # export plans the camera path, then renders: the key is made of the path it renders
        pano.path_for = path_for
        try:
            read_error, rec, sound = pano.export(source, start, end, out, **kw)
        except _TakenOver:
            logger.info("  %s: finished in an interrupted run, taken over", name)
            jsonout.output("taken_over", len(self.taken))
            return self.taken[name], self.data["clips"][name]["pano"], self.sound.get(name)
        finally:
            vars(pano).pop("path_for", None)
        self.add(name, read_error, rec, sound)
        return read_error, rec, sound

    def add(
        self,
        name: str,
        read_error: dict[str, Any] | None,
        pano: dict[str, Any] | None = None,
        sound: str | None = None,
    ) -> None:
        """Record the finished clip ``name`` (no-op for a clip without a key); ``pano``: the
        manifest record of a 360 clip; ``sound``: its manifest ``sound``, if it has one."""
        key = self.keys.get(name)
        if key is None:
            return
        path = self.path.parent / name
        size = path.stat().st_size
        stamp = folders.set_stamp(path)
        with self._lock:
            self.data["clips"][name] = {
                "key": key,
                "size": size,
                "stamp": stamp,
                "read_error": read_error,
                "sound": sound,
            }
            if pano is not None:
                self.data["clips"][name]["pano"] = pano
            cache.save_json(self.path, self.data)
