"""Joined MPEG-TS/PS recordings whose timestamps jump: a stream copy on ffmpeg's clock (#1052).

The media are made here: short low-res parts joined by binary concatenation, so the second
part's timestamps start over (or ahead) where the first ends.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from collections import namedtuple
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import av
import numpy as np
import pytest

from _tsmedia import NUMBERED, PART_S, H, W, join_parts, make_part, numbers
from conftest import StubTranscriber, ffmpeg_found, media_info
from cutpoint import (
    analyze,
    assemble,
    cache,
    cli,
    clips,
    encode,
    extend,
    ffmpeg_utils,
    jsonout,
    stage,
    timing,
    tsrepair,
    ui,
)
from cutpoint.boundaries import SpeechSettings
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import find_tool, probe
from cutpoint.planning import Padding
from cutpoint.styles import get_style
from cutpoint.utils import find_videos

pytestmark = [
    pytest.mark.ffmpeg,
    pytest.mark.skipif(not ffmpeg_found(), reason="ffmpeg not found"),
]


@pytest.fixture(scope="module")
def media(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("tsrepair-media")
    a, b = make_part(d, "a.ts"), make_part(d, "b.ts")
    mpg = [make_part(d, "pa.mpg", fmt="mpeg"), make_part(d, "pb.mpg", fmt="mpeg")]
    mp4 = d / "plain.mp4"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(a), "-c", "copy", str(mp4)],
        check=True,
    )
    return {
        "back": join_parts(d / "back.ts", a, b),  # the second part starts over: 4 s read as 8
        # the second part 30 s on: no time occurs twice, so the part before the join is safe
        "ahead": join_parts(d / "ahead.ts", a, make_part(d, "b30.ts", off=30)),
        "ps": join_parts(d / "back.mpg", *mpg),
        "normal": a,
        "mp4": mp4,
    }


class Scans:
    """Counts the reads of a timing map (``scans``) and the ffmpeg runs of tsrepair, and lets a
    test make the next run fail (``fail``; only the remuxes as the muxers in ``failing`` when
    that is set) or change what it wrote (``after``, given the copy)."""

    def __init__(self, monkeypatch) -> None:
        self.calls: list[list[str]] = []
        self.scans: list[Path] = []
        self.fail: BaseException | None = None
        self.failing: tuple[str, ...] = ()
        self.after = None
        self._real = tsrepair.run_progress
        scan = timing.scan
        monkeypatch.setattr(
            timing, "scan", lambda p, name: (self.scans.append(p), scan(p, name))[1]
        )
        monkeypatch.setattr(tsrepair, "run_progress", self)

    def __call__(self, args, total, label, *rest, **kw):
        self.calls.append(list(args))
        if self.fail is not None and (not self.failing or args[-2] in self.failing):
            # as an ffmpeg killed halfway: a part of the output exists
            Path(args[-1]).write_bytes(b"half") if _is_part(args[-1]) else None
            raise self.fail
        done = self._real(args, total, label, *rest, **kw)
        if self.after is not None and _is_part(args[-1]):
            self.after(Path(args[-1]))
        return done

    @property
    def remuxes(self) -> list[list[str]]:
        return [c for c in self.calls if _is_part(c[-1])]


def _is_part(arg: str) -> bool:
    """Whether ``arg`` names a copy while it is written (of any kind)."""
    return tsrepair._PART.fullmatch(Path(arg).name) is not None


@pytest.fixture
def scans(monkeypatch) -> Scans:
    return Scans(monkeypatch)


def _copy_of(src: Path) -> Path:
    return cache.source_dir(src, create=False) / tsrepair.COPY_FILE


def _no_copy(src: Path) -> None:
    cdir = cache.source_dir(src, create=False)
    assert not [k for k in tsrepair.COPY_KINDS if (cdir / k.file).exists()]
    assert not list(cache.cache_root().glob("*/timeline.*.part.*"))
    assert not (cache.cache_root() / stage.TIMELINE_INDEX).exists()


# --- detection ---------------------------------------------------------------------------------


def test_a_joined_ts_in_a_folder_input_is_found_and_checked(media, scans, tmp_path):
    folder = tmp_path / "recordings"
    folder.mkdir()
    shutil.copy(media["back"], folder / "rec.ts")
    shutil.copy(media["ps"], folder / "rec.mpg")

    found = find_videos([folder])

    assert [p.name for p in found] == ["rec.mpg", "rec.ts"]
    assert all(tsrepair.scanned(probe(p)) for p in found)
    assert all(tsrepair.check(p).remux for p in found)


def test_a_file_pyav_cannot_read_is_judged_by_the_jumps_ffmpeg_logs(
    media, scans, monkeypatch, caplog
):
    """#1978: such a joined recording still gets its copy, with a WARNING; when ffmpeg cannot read
    it either there is no verdict and no crash. Nothing is cached, so the next run reads again."""

    def unreadable(*args, **kw):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(av, "open", unreadable)
    cached = cache.source_dir(media["back"]) / tsrepair.TIMELINE_FILE

    verdict = tsrepair.check(media["back"])
    assert verdict is not None
    assert (verdict.remux, verdict.back) == (True, True)
    assert verdict.read_s == pytest.approx(2 * PART_S, abs=0.5)
    assert tsrepair.check(media["normal"]).remux is False
    scans.fail = FFmpegError("boom")
    assert tsrepair.check(media["back"]) is None

    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 4
    assert not cached.exists()


@pytest.mark.parametrize("version", [1, 2, 3])
@pytest.mark.parametrize("remux", [True, False])
def test_an_older_verdict_counts_only_when_it_made_a_copy(media, scans, remux, version):
    """#1908: on ffmpeg 7.1 the old check could miss a join, version 2 a clock that jumps and
    returns (#1978) and version 3 a join hidden by a picture stamped after it (#2198), so "no
    copy" is checked again; a copy stays, as the projects made from it
    have their times on it."""
    src = media["normal"] if remux else media["back"]
    old = {"version": version, "discontinuities": 1, "probed_s": 4.0, "read_s": 8.0}
    old["remux"] = remux
    cache.save_json(cache.source_dir(src) / tsrepair.TIMELINE_FILE, old)

    assert tsrepair.check(src).remux  # kept, and found now
    assert len(scans.scans) == (0 if remux else 1)


# --- redirect and clock ------------------------------------------------------------------------


def test_reads_go_through_the_copy_and_the_original_stays_the_path(media, scans):
    src = media["back"]
    assert probe(src).duration == pytest.approx(PART_S, abs=0.3)  # as the file says

    record = tsrepair.prepare_sources([src])

    assert record[str(src)]["remuxed"] is True
    assert record[str(src)]["discontinuities"] == 1
    info = probe(src)
    assert info.duration == pytest.approx(2 * PART_S, abs=0.5)
    assert info.path == src
    copy = _copy_of(src)
    assert copy.is_file()
    assert stage.staged_path(str(src)) == str(copy)
    assert stage.timeline_copy(str(src)) == str(copy)
    # the scan and the repair of the recording itself read the original
    assert stage.staged_path(str(src), repaired=False) == str(src)
    with stage.unrepaired():
        assert stage.staged_path(str(src)) == str(src)
        assert stage.timeline_copy(str(src)) == str(copy)  # a probe of the copy, not a read
    assert stage.staged_path(str(src)) == str(copy)


def test_the_copy_is_a_stream_copy_of_both_streams(media, scans):
    src = media["back"]
    tsrepair.prepare_sources([src])

    info = probe(_copy_of(src))

    assert info.container.startswith("matroska")
    assert info.vcodec == "h264"
    assert info.acodec == "aac"
    assert info.audio_streams == 1


def test_a_clip_after_the_join_is_exported_from_the_copy(media, scans, home, tmp_path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = media["back"]
    project = tmp_path / "proj"
    project.mkdir()
    record = tsrepair.prepare_sources([src])
    cand = {"id": "h001", "source": str(src), "start": 5.0, "end": 7.0, "duration": 2.0,
            "score": 90, "label": "late"}  # fmt: skip
    hl = {"style": "funny", "suggested_top": 1, "candidates": [cand],
          "sources": [{"path": str(src), "duration": 8.0, "timeline": record[str(src)]}]}  # fmt: skip
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")

    out = clips.export_clips(project, selection=clips.Selection(top=1))

    exported = sorted(out.glob("*.mp4"))
    assert len(exported) == 1
    assert exported[0].stat().st_size > 0
    assert probe(exported[0]).duration == pytest.approx(2.0, abs=0.4)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["clips"][0]["source"] == str(src)
    # the copy a project needs is made again by clips when it is gone
    _copy_of(src).unlink()
    scans.calls.clear()
    clips.export_clips(project, selection=clips.Selection(top=1), force=True)
    assert _copy_of(src).is_file()
    assert len(scans.remuxes) == 1


def test_analyze_records_the_original_and_the_playing_length(media, scans, monkeypatch):
    monkeypatch.setattr(analyze, "Transcriber", StubTranscriber)
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = media["back"]
    proj = cache.cache_root().parent / "proj"

    analyze.analyze(
        src, get_style("funny"), proj, vision=False, use_scenes=False,
        skip=["reactions", "keyframes", "crashes", "dialogue"],
    )  # fmt: skip

    hl = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    (entry,) = hl["sources"]
    assert entry["path"] == str(src)
    assert entry["duration"] == pytest.approx(2 * PART_S, abs=0.5)
    assert entry["timeline"]["remuxed"] is True
    assert entry["timeline"]["probed_s"] == pytest.approx(PART_S, abs=0.3)
    assert all(c["source"] == str(src) for c in hl["candidates"])


# --- cache and lifecycle -----------------------------------------------------------------------


def test_a_second_prepare_runs_no_ffmpeg(media, scans):
    src = media["back"]
    first = tsrepair.prepare_sources([src])

    assert (len(scans.scans), len(scans.calls)) == (1, 1)  # the map and the remux
    assert tsrepair.prepare_sources([src]) == first
    assert (len(scans.scans), len(scans.calls)) == (1, 1)


def test_a_changed_source_is_checked_again_and_read_in_place_until_then(media, scans, tmp_path):
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["back"], src)
    tsrepair.prepare_sources([src])
    assert stage.staged_path(str(src)) == str(_copy_of(src))
    scans.scans.clear()

    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    stage.reload_stage_index()  # a new process: the index entry no longer matches the source
    assert stage.staged_path(str(src)) == str(src)
    tsrepair.prepare_sources([src])
    assert len(scans.scans) == 1
    assert stage.staged_path(str(src)) != str(src)


@pytest.mark.parametrize(
    "failure", [FFmpegError("boom"), KeyboardInterrupt()], ids=["fails", "ctrl-c"]
)
def test_a_failed_or_cancelled_remux_leaves_no_part_and_no_index_entry(media, scans, failure):
    src = media["back"]
    verdict = tsrepair.check(src)
    assert verdict is not None
    scans.fail = failure
    crashed = isinstance(failure, KeyboardInterrupt)

    if crashed:
        with pytest.raises(KeyboardInterrupt):
            tsrepair.ensure_copy(src, verdict)
    else:
        assert tsrepair.ensure_copy(src, verdict) is None

    assert len(scans.remuxes) == 1
    _no_copy(src)
    assert stage.staged_path(str(src)) == str(src)


def test_a_failed_remux_warns_and_the_source_is_read_in_place(media, scans, monkeypatch, caplog):
    result = jsonout.Result("test")
    monkeypatch.setattr(jsonout, "_active", result)
    src = media["back"]
    tsrepair.check(src)
    scans.fail = FFmpegError("boom")

    assert tsrepair.prepare_sources([src]) == {}

    assert [w["code"] for w in result.warnings] == ["timeline_remux_failed"]
    assert result.warnings[0]["files"] == [str(src.absolute())]
    assert "WARNING" in {r.levelname for r in caplog.records}
    assert probe(src).duration == pytest.approx(PART_S, abs=0.3)


def test_a_part_of_a_dead_run_is_removed_before_the_next_remux(media, scans):
    src = media["back"]
    cdir = cache.source_dir(src)
    stale = cdir / "timeline.5000000000.0a1b2c3d.part.mkv"  # no such process
    stale.write_bytes(b"half")

    tsrepair.prepare_sources([src])

    assert not stale.exists()
    assert _copy_of(src).is_file()
    assert not list(cdir.glob("timeline.*.part.mkv"))


FREE = namedtuple("FREE", "total used free")


def test_too_little_free_space_warns_and_continues(media, scans, monkeypatch):
    result = jsonout.Result("test")
    monkeypatch.setattr(jsonout, "_active", result)
    monkeypatch.setattr(tsrepair.shutil, "disk_usage", lambda p: FREE(10, 10, 0))
    src = media["back"]

    assert tsrepair.prepare_sources([src]) == {}
    assert tsrepair.prepare_sources([src], required=["other.ts"]) == {}

    assert [w["code"] for w in result.warnings] == ["timeline_remux_failed"]
    assert "too little free space" in result.warnings[0]["message"]
    assert not scans.remuxes
    _no_copy(src)


def test_a_required_source_without_a_copy_stops_the_run(media, scans, monkeypatch):
    monkeypatch.setattr(tsrepair.shutil, "disk_usage", lambda p: FREE(10, 10, 0))
    src = media["back"]

    with pytest.raises(FFmpegError, match="stream copy"):
        tsrepair.prepare_sources([src], required=[str(src)])


def _fill_cache(src: Path) -> Path:
    cdir = cache.source_dir(src)
    (cdir / "scenes").mkdir()
    (cdir / "scenes" / "cuts.json").write_text("[]", encoding="utf-8")
    for name in ("read_errors.json", "scenes-0.json", "audio16k.wav", "audio16k-tracks.json", "audio16k-clock.json",
                 "loudness.json", "transcript-small.json", "fallback-transcript-small.json"):  # fmt: skip
        (cdir / name).write_text("x", encoding="utf-8")
    return cdir


def test_the_first_copy_drops_the_cut_short_caches_and_keeps_the_audio(media, scans):
    src = media["back"]
    cdir = _fill_cache(src)

    assert tsrepair.prepare_sources([src])

    assert sorted(p.name for p in cdir.iterdir()) == [
        "audio16k-clock.json", "audio16k-tracks.json", "audio16k.wav",
        "fallback-transcript-small.json",
        "loudness.json", "timeline.json", "timeline.mkv", "timing.json", "transcript-small.json",
    ]  # fmt: skip


def test_an_unmarked_source_keeps_all_its_caches(media, scans):
    src = media["normal"]
    cdir = _fill_cache(src)
    before = sorted(p.name for p in cdir.rglob("*"))

    assert not tsrepair.check(src).remux

    own = ("timeline.json", "timing.json")
    assert sorted(p.name for p in cdir.rglob("*") if p.name not in own) == before


def test_json_envelope_carries_the_warning_code(media, scans, monkeypatch, capsys):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = media["back"]

    code = cli.main(["detect", str(src), "--no-vision-detect", "--json"])

    assert code == 0
    envelope = json.loads(capsys.readouterr().out)
    warnings = [w for w in envelope["warnings"] if w["code"] == "timeline_remuxed"]
    assert len(warnings) == 1
    assert warnings[0]["files"] == [str(src.absolute())]
    assert _copy_of(src).is_file()


# --- UI ----------------------------------------------------------------------------------------


def test_media_key_changes_when_a_copy_exists(media, scans):
    src = media["back"]
    before = ui.Media.key(src)

    tsrepair.prepare_sources([src])

    after = ui.Media.key(src)
    assert before and after and before != after
    _copy_of(src).unlink()
    assert ui.Media.key(src) == before


# --- review fixes (#1052) ----------------------------------------------------------------------


def _sentinel(cdir: Path) -> Path:
    """A cache file of a read of the recording cut short, next to the ones a copy keeps."""
    (cdir / "audio16k.wav").write_text("x", encoding="utf-8")
    (cdir / "loudness.json").write_text("x", encoding="utf-8")
    (cdir / "transcript-small.json").write_text("x", encoding="utf-8")
    sentinel = cdir / "scenes-v3.json"
    sentinel.write_text("x", encoding="utf-8")
    return sentinel


def _kept(cdir: Path) -> bool:
    return all(
        (cdir / n).exists() for n in ("audio16k.wav", "loudness.json", "transcript-small.json")
    )


def test_caches_read_without_a_copy_are_dropped_by_the_next_successful_copy(
    media, scans, monkeypatch, tmp_path
):
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["back"], src)
    with monkeypatch.context() as m:
        m.setattr(tsrepair.shutil, "disk_usage", lambda p: FREE(10, 10, 0))
        assert tsrepair.prepare_sources([src]) == {}  # read in place
    tsrepair._FAILED.clear()  # a later run: the failed copy is tried again
    cdir = cache.source_dir(src)
    sentinel = _sentinel(cdir)  # a read in place caches a cut-short result
    assert "copy_size" not in json.loads((cdir / "timeline.json").read_text(encoding="utf-8"))

    assert tsrepair.prepare_sources([src])

    assert not sentinel.exists()
    assert _kept(cdir)
    # the copy is there now: later reads cache against it and stay
    again = _sentinel(cdir)
    assert tsrepair.prepare_sources([src])
    assert again.exists()


def test_a_lost_copy_that_cannot_be_made_again_marks_the_caches_for_the_next_copy(
    media, scans, monkeypatch, tmp_path
):
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["back"], src)
    assert tsrepair.prepare_sources([src])
    cdir = cache.source_dir(src)
    (cdir / tsrepair.COPY_FILE).unlink()
    with monkeypatch.context() as m:
        m.setattr(tsrepair.shutil, "disk_usage", lambda p: FREE(10, 10, 0))
        assert tsrepair.prepare_sources([src]) == {}
    tsrepair._FAILED.clear()  # a later run: the failed copy is tried again
    sentinel = _sentinel(cdir)

    assert tsrepair.prepare_sources([src])

    assert not sentinel.exists()
    assert _kept(cdir)
    assert (cdir / tsrepair.COPY_FILE).is_file()


def test_a_source_replaced_at_its_path_stops_getting_the_old_copy(
    media, scans, monkeypatch, tmp_path
):
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["back"], src)
    tsrepair.prepare_sources([src])
    assert stage.staged_path(str(src)) == str(_copy_of(src))  # remembered
    assert stage.timeline_copy(str(src)) == str(_copy_of(src))
    reloads: list[int] = []
    real = stage.reload_stage_index
    monkeypatch.setattr(stage, "reload_stage_index", lambda: (reloads.append(1), real()))

    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    assert stage.staged_path(str(src)) == str(src)
    assert stage.timeline_copy(str(src)) is None
    assert reloads == []


@pytest.mark.parametrize("case", ["check-raised", "no-verdict", "no-remux"])
def test_a_required_source_without_a_verdict_to_copy_stops_the_run(media, scans, monkeypatch, case):
    src = {"check-raised": media["back"], "no-verdict": media["mp4"], "no-remux": media["normal"]}[
        case
    ]
    if case == "check-raised":

        def boom(path, info=None):
            raise OSError("unreadable")

        monkeypatch.setattr(tsrepair, "check", boom)

    with pytest.raises(FFmpegError, match="its times are on the timeline of its stream copy"):
        tsrepair.prepare_sources([src], required=[str(src)])


def test_a_missing_required_source_is_left_to_the_callers_read(media, scans, tmp_path):
    gone = tmp_path / "gone.ts"

    try:
        assert tsrepair.prepare_sources([gone], required=[str(gone)]) == {}
    except FFmpegError as err:  # pragma: no cover - the failure being tested
        pytest.fail(f"a missing file must not raise the no-copy error: {err}")


def test_a_copy_missing_from_the_shared_index_is_found_from_the_sources_own_folder(
    media, scans, tmp_path
):
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["back"], src)
    tsrepair.prepare_sources([src])
    copy = _copy_of(src)
    index_path = cache.cache_root() / stage.TIMELINE_INDEX
    # two runs wrote the index at once and this source's entry was lost (another one stays)
    index_path.write_text(json.dumps({"other": {"file": "x", "size": 1, "mtime_ns": 1, "copy_size": 1}}),
                          encoding="utf-8")  # fmt: skip
    stage.reload_stage_index()

    assert stage.staged_path(str(src)) == str(copy)

    timeline = copy.parent / tsrepair.TIMELINE_FILE
    data = json.loads(timeline.read_text(encoding="utf-8"))
    data["copy_size"] += 1
    timeline.write_text(json.dumps(data), encoding="utf-8")
    stage.reload_stage_index()

    assert stage.staged_path(str(src)) == str(src)


# --- review fixes, cycle 2 (#1062) -------------------------------------------------------------


def _exported(media, tmp_path) -> tuple[Path, Path]:
    """``(source, clips folder)`` of one clip after the join, exported from the copy."""
    src = media["back"]
    project = tmp_path / "proj"
    project.mkdir()
    record = tsrepair.prepare_sources([src])
    cand = {"id": "h001", "source": str(src), "start": 5.0, "end": 7.0, "duration": 2.0,
            "score": 90, "label": "late"}  # fmt: skip
    hl = {"style": "funny", "suggested_top": 1, "candidates": [cand],
          "sources": [{"path": str(src), "duration": 8.0, "timeline": record[str(src)]}]}  # fmt: skip
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    return src, clips.export_clips(project, selection=clips.Selection(top=1))


def test_extend_makes_the_copy_again_when_it_is_gone(media, scans, home, tmp_path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src, out = _exported(media, tmp_path)
    _copy_of(src).unlink()
    scans.calls.clear()

    ext = extend.extend_clips(out, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))

    assert len(scans.remuxes) == 1
    assert _copy_of(src).is_file()
    (clip,) = sorted(ext.glob("*.mp4"))
    assert probe(clip).duration == pytest.approx(4.0, abs=0.5)


def test_extend_never_reads_a_remuxed_source_in_place(media, scans, home, tmp_path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src, out = _exported(media, tmp_path)
    _copy_of(src).unlink()
    monkeypatch.setattr(tsrepair.shutil, "disk_usage", lambda p: FREE(10, 10, 0))

    with pytest.raises(FFmpegError, match="stream copy"):
        extend.extend_clips(out, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))


def test_a_failed_copy_is_not_tried_again_but_still_warned_of(media, scans, monkeypatch, caplog):
    src = media["back"]
    with monkeypatch.context() as m:
        m.setattr(tsrepair.shutil, "disk_usage", lambda p: FREE(10, 10, 0))
        assert tsrepair.prepare_sources([src]) == {}
    logged = len([r for r in caplog.records if r.levelname == "WARNING"])
    assert logged == 1
    result = jsonout.Result("test")
    monkeypatch.setattr(jsonout, "_active", result)

    # space is free again, but this run already read the source as it is
    assert tsrepair.prepare_sources([src]) == {}
    assert tsrepair.prepare_sources([src]) == {}

    assert not scans.remuxes
    _no_copy(src)
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == logged
    assert [w["code"] for w in result.warnings] == ["timeline_remux_failed"]
    # a new process (state reset) tries again
    from cutpoint import state  # noqa: PLC0415

    state.reset_state()
    assert tsrepair.prepare_sources([src])


def test_a_part_name_is_unique_per_remux(media, scans):
    src = media["back"]
    tsrepair.prepare_sources([src])
    names = [Path(c[-1]).name for c in scans.remuxes]
    assert len(names) == 1
    assert tsrepair._PART.fullmatch(names[0])
    assert names[0].startswith(f"timeline.{os.getpid()}.")
    # an MPEG-TS's copy is still Matroska, with the same command (#2197 changed program streams)
    assert names[0].endswith(".part.mkv")
    assert scans.remuxes[0][-3:-1] == ["-f", "matroska"]


def test_a_second_run_waits_for_the_copy_and_uses_it(media, scans, monkeypatch, tmp_path):
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["back"], src)
    verdict = tsrepair.check(src)
    assert verdict is not None
    first_in = threading.Event()
    release = threading.Event()
    real = scans._real

    def slow(args, total, label, *rest, **kw):
        scans.calls.append(list(args))
        first_in.set()
        assert release.wait(30)
        return real(args, total, label, *rest, **kw)

    monkeypatch.setattr(tsrepair, "run_progress", slow)
    try:
        results: list[Path | None] = []
        t1 = threading.Thread(target=lambda: results.append(tsrepair.ensure_copy(src, verdict)))
        t1.start()
        assert first_in.wait(30)
        t2 = threading.Thread(target=lambda: results.append(tsrepair.ensure_copy(src, verdict)))
        t2.start()
        t2.join(1.0)
        assert t2.is_alive()  # waiting for the first run's lock
        release.set()
        t1.join(60)
        t2.join(60)
    finally:
        release.set()
    assert results == [_copy_of(src), _copy_of(src)]
    assert len(scans.remuxes) == 1  # the second run found the copy the first one made
    assert not list(cache.source_dir(src).glob("timeline.*.part.mkv"))
    assert (cache.source_dir(src) / ".timeline.cutpoint-lock").exists() is False


def test_the_lock_file_survives_the_drop_of_stale_caches(media, scans, tmp_path):
    cdir = cache.source_dir(media["back"])
    lock = cdir / ".timeline.cutpoint-lock"
    lock.write_text("x", encoding="utf-8")
    other = cdir / "scenes-v3.json"
    other.write_text("x", encoding="utf-8")

    tsrepair._drop_stale_caches(cdir)

    assert lock.exists()
    assert not other.exists()


def test_register_writes_the_timeline_index_under_its_lock(home, tmp_path, monkeypatch):
    """A249: another run holding the index lock makes ``_register`` wait, then log and carry on
    (the copy is still found from its cache folder); entries already in the index stay."""
    root = cache.cache_root()
    root.mkdir(parents=True, exist_ok=True)
    copy = root / "x" / "timeline.mkv"
    copy.parent.mkdir()
    copy.write_bytes(b"copy")
    src = tmp_path / "a.ts"
    src.write_bytes(b"src")
    path = root / stage.TIMELINE_INDEX
    path.write_text(json.dumps({"older": {"file": "y/timeline.mkv"}}), encoding="utf-8")
    monkeypatch.setattr(stage, "_LOCK_WAIT_S", 0.2)

    with stage.index_lock(path):
        tsrepair._register("k", copy, src.stat())  # no raise
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {"older"}
    tsrepair._register("k", copy, src.stat())

    assert set(json.loads(path.read_text(encoding="utf-8"))) == {"older", "k"}


# --- kinds of copy -----------------------------------------------------------------------------


def test_the_kinds_of_copy_and_the_ones_looked_for():
    kinds = (tsrepair.MATROSKA, tsrepair.PROGRAM_STREAM, tsrepair.TRANSPORT_STREAM)
    assert [(k.file, k.muxer, k.part_glob) for k in kinds] == [
        ("timeline.mkv", "matroska", "timeline.*.part.mkv"),
        ("timeline.mpg", "mpeg", "timeline.*.part.mpg"),
        ("timeline.ts", "mpegts", "timeline.*.part.ts"),
    ]
    # every kind written is looked for, a Matroska copy made before first (kept, #2197); no copy
    # is written as an MPEG-TS yet (a clip of one is not right yet)
    assert kinds[:2] == tsrepair.COPY_KINDS


@pytest.mark.parametrize(
    ("container", "vcodec", "acodec", "audio", "kind"),
    [
        ("mpegts", "h264", "aac", 1, tsrepair.MATROSKA),
        ("mpeg", "mpeg2video", "mp2", 1, tsrepair.PROGRAM_STREAM),
        ("mpeg", "mpeg2video", None, 0, tsrepair.PROGRAM_STREAM),
        ("mpeg", "mpeg2video", "aac", 1, tsrepair.MATROSKA),
        ("mpeg", "hevc", "mp2", 1, tsrepair.MATROSKA),
        ("mpeg", "mpeg4", "mp2", 1, tsrepair.MATROSKA),
    ],
    ids=["ts", "ps", "ps without sound", "ps with aac", "ps with hevc", "ps with mpeg-4"],
)
def test_a_new_copy_is_made_in_the_kind_its_recording_can_be_held_in(
    container, vcodec, acodec, audio, kind
):
    """#2197: a program stream's copy is one too, as the ``mpeg`` muxer takes its pictures
    without a timestamp (Matroska refuses them); one with a codec that muxer cannot write (it
    refuses AAC, and writes HEVC or MPEG-4 as MPEG video) gets a Matroska copy, as any other
    recording."""
    info = media_info(Path("rec"), container=container, vcodec=vcodec, acodec=acodec,
                      audio_streams=audio)  # fmt: skip

    assert tsrepair.copy_kind(Path("rec"), info) is kind


@pytest.mark.parametrize(
    ("codecs", "kind"),
    [(["ac3", "mp2"], tsrepair.PROGRAM_STREAM), (["mp2", "aac"], tsrepair.MATROSKA)],
    ids=["both written", "the second one aac"],
)
def test_a_program_stream_with_two_sound_tracks_is_held_by_both(monkeypatch, codecs, kind):
    """#2197: the probe names the first track's codec only, so the others are probed: a program
    stream is copied as one only when the ``mpeg`` muxer writes every track."""
    streams = [{"codec_type": "video", "codec_name": "mpeg2video"}]
    streams += [{"codec_type": "audio", "codec_name": c} for c in codecs]
    monkeypatch.setattr(tsrepair, "ffprobe_json", lambda *a, **kw: {"streams": streams})
    info = media_info(Path("rec"), container="mpeg", vcodec="mpeg2video", acodec=codecs[0],
                      audio_streams=2)  # fmt: skip

    assert tsrepair.copy_kind(Path("rec"), info) is kind


def test_a_failed_probe_of_the_sound_tracks_is_a_copy_that_could_not_be_made(
    media, scans, monkeypatch
):
    """PR #2218 review: a failed (or timed out) probe of the sound tracks of a program stream with
    two was not caught as a failed probe of the recording is, so it stopped the command; it is a
    copy that could not be made: the warning, and the recording is read as it is."""
    result = jsonout.Result("test")
    monkeypatch.setattr(jsonout, "_active", result)
    src = media["ps"]
    verdict = tsrepair.check(src)
    assert verdict is not None
    info = media_info(src, container="mpeg", vcodec="mpeg2video", acodec="mp2", audio_streams=2)
    monkeypatch.setattr(tsrepair, "probe", lambda path: info)

    def timed_out(*args, **kw):
        raise FFmpegError("ffprobe timed out")

    monkeypatch.setattr(tsrepair, "ffprobe_json", timed_out)

    assert tsrepair.ensure_copy(src, verdict) is None

    assert [w["code"] for w in result.warnings] == ["timeline_remux_failed"]
    assert "ffprobe failed: ffprobe timed out" in result.warnings[0]["message"]
    assert not scans.remuxes
    _no_copy(src)


def _listed_in(cdir: Path, entry_file: str | None, src: Path) -> Path:
    """The timeline index with an entry for ``src`` naming ``entry_file`` (below the cache
    folder; None: no entry, as when it was lost) and the copy's size as ``copy_size``."""
    index = cache.cache_root() / stage.TIMELINE_INDEX
    other = {"file": "x/timeline.mkv", "size": 1, "mtime_ns": 1, "copy_size": 1}
    data: dict = {"other": other}
    if entry_file is not None:
        st = src.stat()
        size = (cache.cache_root() / entry_file).stat().st_size
        data[stage.stage_key(src)] = {"file": entry_file, "size": st.st_size,
                                      "mtime_ns": st.st_mtime_ns, "copy_size": size}  # fmt: skip
    index.write_text(json.dumps(data), encoding="utf-8")
    return index


@pytest.mark.parametrize(
    ("listed", "kept"),
    [
        (None, "timeline.mkv"),
        ("timeline.mkv", "timeline.mkv"),
        ("timeline.mpg", "timeline.mpg"),
        ("timeline.ts", "timeline.mkv"),
        ("timeline.json", "timeline.mkv"),
        ("../other/timeline.mkv", "timeline.mkv"),
    ],
)
def test_only_a_copy_of_a_sources_own_folder_is_kept(scans, tmp_path, listed, kept):
    """The copy of the index entry (or, without one, of the source's own folder) counts only as
    a copy of a kind looked for (``timeline.mkv``, ``.mpg``, ``.ts``) in that folder: an entry
    naming another file of it or another folder's copy is listed again as the folder's copy
    (a Matroska one first, of the size its folder records), with no remux."""
    src = tmp_path / "rec.ts"
    src.write_bytes(b"src")
    cdir = cache.source_dir(src)
    copy = cdir / "timeline.mkv"
    copy.write_bytes(b"")
    verdict = tsrepair.Verdict(1, 4.0, 8.0, True, True)
    (cdir / tsrepair.TIMELINE_FILE).write_text(
        json.dumps({**verdict.to_json(), "copy_size": 0}), encoding="utf-8"
    )
    entry_file = None
    if listed is not None:
        target = (cdir / listed).resolve()
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"")
        entry_file = target.relative_to(cache.cache_root().resolve()).as_posix()
    index = _listed_in(cdir, entry_file, src)
    want = cdir / kept

    if listed is None:
        assert stage.timeline_copy(str(src)) == str(copy)  # from its own folder
    else:
        assert tsrepair._registered(stage.stage_key(src), cdir, src.stat()) == (
            want if listed == kept else None
        )
    assert tsrepair.ensure_copy(src, verdict) == want
    assert not scans.remuxes
    assert json.loads(index.read_text(encoding="utf-8"))[stage.stage_key(src)]["file"] == (
        f"{cdir.name}/{kept}"
    )
    assert stage.timeline_copy(str(src)) == str(want)


@pytest.mark.parametrize("stray", ["timeline.mkv"])
def test_a_stray_copy_is_not_read_and_a_new_copy_replaces_it(media, scans, tmp_path, stray):
    """#2197: a copy of a kind looked for that is not the one its folder records (another
    size: an older copy, or a stray file) is not the source's copy, the Matroska copy looked for
    first included: the source is read itself, and its new copy (a program stream's) removes it,
    holding the copy's lock, while it is still there as the new one is written (else it would be
    found before the new one)."""
    src = tmp_path / "rec.mpg"
    shutil.copyfile(media["ps"], src)
    verdict = tsrepair.check(src)
    assert verdict is not None and verdict.remux
    cdir = cache.source_dir(src)
    (cdir / stray).write_bytes(b"old")
    stored = json.loads((cdir / tsrepair.TIMELINE_FILE).read_text(encoding="utf-8"))
    (cdir / tsrepair.TIMELINE_FILE).write_text(
        json.dumps({**stored, "copy_size": 12345}), encoding="utf-8"
    )
    _listed_in(cdir, None, src)
    seen: list[tuple[bool, bool]] = []
    scans.after = lambda part: seen.append(
        ((cdir / stray).exists(), (cdir / ".timeline.cutpoint-lock").exists())
    )

    assert stage.timeline_copy(str(src)) is None
    assert tsrepair.ensure_copy(src, verdict) == cdir / "timeline.mpg"

    assert seen == [(True, True)]
    assert not (cdir / stray).exists()
    assert stage.timeline_copy(str(src)) == str(cdir / "timeline.mpg")


def test_the_parts_of_every_kind_are_cleaned_and_the_copies_kept(tmp_path):
    """Of the parts of the kinds of copy only those of dead runs are removed before a remux; a
    first copy drops the folder's other files, but no copy and no part of a live run."""
    src = tmp_path / "rec.ts"
    src.write_bytes(b"src")
    cdir = cache.source_dir(src)
    live = [f"timeline.{os.getpid()}.0a1b2c3d.part.{k.ext}" for k in tsrepair.COPY_KINDS]
    dead = [f"timeline.5000000000.0a1b2c3d.part.{k.ext}" for k in tsrepair.COPY_KINDS]
    names = ["timeline.mkv", "timeline.ts", "timeline.mpg", *live, *dead, "scenes-v3.json"]
    for name in names:
        (cdir / name).write_bytes(b"x")

    def left() -> list[str]:
        return [n for n in names if (cdir / n).exists()]

    tsrepair._clean_parts(cdir)
    assert left() == [n for n in names if n not in dead]
    tsrepair._drop_stale_caches(cdir)
    # a timeline.ts is no copy (none is written as one yet): it goes as any other file
    assert left() == ["timeline.mkv", "timeline.mpg", *live]


# --- program streams (#2197) -------------------------------------------------------------------

PS_FPS = 25
PS_FRAMES = 100  # per part (4 s)


def _ps_part(d: Path, name: str, *, first: int, off: float, bframes: int) -> Path:
    """A 4 s part of a program stream as a DVD holds it (MPEG-2 at 4 Mbit/s, MP2 sound) whose
    frames show their number from ``first`` (:func:`_tsmedia.numbers`); ``off`` shifts its
    timestamps. Its packs hold up to 8 kB, so pictures without a timestamp of their own are
    many, B-frames or none (as the packs of a real recording at a higher rate)."""
    out = d / name
    args = [find_tool("ffmpeg"), "-v", "fatal", "-y", "-f", "lavfi", "-i",
            f"color=gray:s=768x432:r={PS_FPS}:d={PART_S}", "-f", "lavfi", "-i",
            f"sine=frequency=440:sample_rate=48000:duration={PART_S}",
            "-vf", NUMBERED.format(n=f"N+{first}"), "-c:v", "mpeg2video", "-b:v", "4M",
            "-bf", str(bframes), "-g", "15", "-pix_fmt", "yuv420p", "-c:a", "mp2",
            "-packetsize", "8192", "-output_ts_offset", str(off), "-f", "mpeg", str(out)]  # fmt: skip
    subprocess.run(args, check=True, timeout=120)
    return out


def _stamped_ps(d: Path) -> Path:
    """A joined program stream (the second part starts over) whose pictures all have a
    timestamp, as Matroska takes them: each picture (noise at 8 Mbit/s) fills packs of its own."""
    part = d / "s.mpg"
    args = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
            f"testsrc2=s=352x288:r={PS_FPS}:d={PART_S}", "-f", "lavfi", "-i",
            f"sine=frequency=440:sample_rate=48000:duration={PART_S}",
            "-vf", "noise=alls=60:allf=t", "-c:v", "mpeg2video", "-b:v", "8M", "-bf", "0",
            "-g", "15", "-pix_fmt", "yuv420p", "-c:a", "mp2", "-f", "mpeg", str(part)]  # fmt: skip
    subprocess.run(args, check=True, timeout=120)
    src = join_parts(d / "stamped.mpg", part, part)
    assert all("pts" in p for p in _packets(src, "v:0"))
    return src


def _packets(path: Path, streams: str) -> list[dict]:
    return ffmpeg_utils.ffprobe_json(path, entries="packet=pts", streams=streams)["packets"]


def _sound_level(clip: Path) -> float:
    """The peak of ``clip``'s sound (0-1)."""
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(clip), "-map", "0:a:0", "-ac", "1",
            "-f", "f32le", "-"]  # fmt: skip
    data = subprocess.run(args, check=True, capture_output=True, timeout=120).stdout
    samples = np.frombuffer(data, np.float32)
    return float(np.abs(samples).max()) if samples.size else 0.0


@pytest.mark.slow
@pytest.mark.parametrize("bframes", [2, 0], ids=["B-frames", "no B-frames"])
@pytest.mark.parametrize("ahead", [False, True], ids=["back", "ahead"])
def test_a_joined_program_stream_gets_a_program_stream_copy(
    scans, tmp_path, monkeypatch, bframes, ahead
):
    """#2197: the pictures of a program stream that start no packet of their own have no
    timestamp, and the Matroska copy refused them, so a joined ``.mpg`` got no copy (on ffmpeg
    6.1 and 9.0): its clips stopped at the probed length (a jump back) or froze (ahead). It gets
    a copy as a program stream, which passes the check, plays as long as the recording with its
    jump taken out, holds every packet, and gives clips across and after the join that run on."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    parts = [
        _ps_part(tmp_path, f"{i}.mpg", first=PS_FRAMES * i, off=100.0 * i * ahead, bframes=bframes)
        for i in (0, 1)
    ]
    src = join_parts(tmp_path / "rec.mpg", *parts)
    assert any("pts" not in p for p in _packets(src, "v:0"))  # what Matroska refused

    record = tsrepair.prepare_sources([src])

    assert record[str(src)]["remuxed"] is True
    copy = Path(stage.timeline_copy(str(src)))
    assert copy == cache.source_dir(src) / "timeline.mpg"
    verdict = tsrepair.check(src)
    info = probe(src)  # of the copy
    assert info.container == "mpeg"
    cdir = cache.source_dir(src)
    assert tsrepair.copy_fault(copy, verdict, info, cdir / timing.MAP_FILE, src) == ""
    with av.open(str(copy)) as media:
        walk = timing.walk(media)
        while True:
            try:
                next(walk)
            except StopIteration as done:
                found = done.value
                break
    plays = max(s.end for s in found.streams) - min(s.start for s in found.streams)
    assert plays == pytest.approx(verdict.read_s, abs=1 / PS_FPS)
    # each part starts on a key frame: no muxer leaves a packet out
    for streams in ("v:0", "a:0"):
        assert len(_packets(copy, streams)) == len(_packets(src, streams))
    fmt = encode.OutputFormat(W, H, PS_FPS)
    for start in (3.0, 5.5):  # across the join (at 4 s), and after it
        out = tmp_path / f"clip-{start}.mp4"
        assert encode.export_clip_checked(src, info, start, start + 2.0, out, fmt, False) is None
        first = round((start - info.vstart) * PS_FPS)
        assert numbers(out) == list(range(first, first + 2 * PS_FPS))
        assert _sound_level(out) > 0.1


@pytest.mark.slow
def test_a_program_stream_whose_copy_as_one_fails_gets_a_matroska_copy(
    scans, monkeypatch, tmp_path
):
    """#2197: when the copy as a program stream fails (here its ffmpeg run fails), a Matroska
    copy is made, as before this copy kind (main's: right for a program stream whose pictures
    all have a timestamp), and checked; when that fails too, there is no copy, as before: a
    WARNING, and the recording is read as it is. No part of either is left."""
    result = jsonout.Result("test")
    monkeypatch.setattr(jsonout, "_active", result)
    src = _stamped_ps(tmp_path)
    verdict = tsrepair.check(src)
    assert verdict is not None
    scans.fail, scans.failing = FFmpegError("Nothing was written into output file"), ("mpeg",)

    copy = tsrepair.ensure_copy(src, verdict)

    assert copy == cache.source_dir(src) / "timeline.mkv"
    assert [c[-2] for c in scans.remuxes] == ["mpeg", "matroska"]
    assert probe(src).container.startswith("matroska")
    assert not list(cache.source_dir(src).glob("timeline.*.part.*"))
    assert not result.warnings

    copy.unlink()
    stage.reload_stage_index()
    scans.calls.clear()
    scans.failing = ("mpeg", "matroska")
    assert tsrepair.ensure_copy(src, verdict) is None
    assert [c[-2] for c in scans.remuxes] == ["mpeg", "matroska"]
    assert [w["code"] for w in result.warnings] == ["timeline_remux_failed"]
    # PR #2218 review: the warning names why each copy failed, not the last one alone
    why = "ffmpeg failed: Nothing was written into output file"
    assert f"({why}; as matroska: {why}); it is read" in result.warnings[0]["message"]
    assert stage.staged_path(str(src)) == str(src)
    assert not list(cache.source_dir(src).glob("timeline.*.part.*"))
    assert not (cache.source_dir(src) / "timeline.mpg").exists()


@pytest.mark.parametrize("lost", [False, True], ids=["listed", "lost from the index"])
def test_a_program_stream_keeps_its_matroska_copy(media, scans, tmp_path, lost):
    """#2197: a program stream whose pictures all carried a timestamp got a Matroska copy before:
    it is kept and read (no remux, nothing made again), also when the shared index lost it."""
    src = tmp_path / "rec.mpg"
    shutil.copyfile(media["ps"], src)
    verdict = tsrepair.check(src)
    cdir = cache.source_dir(src)
    old = cdir / "timeline.mkv"
    old.write_bytes(b"an older copy")
    (cdir / tsrepair.TIMELINE_FILE).write_text(
        json.dumps({**verdict.to_json(), "copy_size": old.stat().st_size}), encoding="utf-8"
    )
    _listed_in(cdir, None if lost else old.relative_to(cache.cache_root()).as_posix(), src)
    stage.reload_stage_index()

    assert tsrepair.ensure_copy(src, verdict) == old

    assert not scans.calls
    assert stage.timeline_copy(str(src)) == str(old)
    assert not (cdir / "timeline.mpg").exists()


@pytest.mark.slow
@pytest.mark.parametrize("then", ["check", "ffmpeg"], ids=["fails its check", "ffmpeg fails"])
def test_a_copy_that_fails_its_check_is_not_used(scans, monkeypatch, tmp_path, then):
    """A copy whose timestamps still jump (here the copy written twice over, as a join) is
    removed; a program stream's is made again as a Matroska copy, and when that fails too (its
    check or its ffmpeg run), it is warned of as a copy that could not be made, naming why each
    failed (PR #2218 review: the first was only logged), and the recording is read as it is."""
    result = jsonout.Result("test")
    monkeypatch.setattr(jsonout, "_active", result)
    src = _stamped_ps(tmp_path)
    if then == "check":
        scans.after = lambda part: part.write_bytes(part.read_bytes() * 2)
    else:
        scans.after = lambda p: p.write_bytes(p.read_bytes() * 2) if p.suffix == ".mpg" else None
        scans.fail, scans.failing = FFmpegError("boom"), ("matroska",)

    assert tsrepair.prepare_sources([src]) == {}

    assert [c[-2] for c in scans.remuxes] == ["mpeg", "matroska"]
    assert [w["code"] for w in result.warnings] == ["timeline_remux_failed"]
    second = {"check": "the copy was wrong: ", "ffmpeg": "ffmpeg failed: boom"}
    message = result.warnings[0]["message"]
    assert "(the copy was wrong: its timestamps still jump at " in message
    assert f"; as matroska: {second[then]}" in message
    _no_copy(src)
    assert stage.staged_path(str(src)) == str(src)


@pytest.mark.slow
def test_a_program_stream_copy_that_fails_its_check_is_made_as_matroska(scans, tmp_path):
    """#2197: a program stream's copy that fails the check (written twice over) gives way to a
    Matroska copy, which passes it."""
    src = _stamped_ps(tmp_path)
    scans.after = lambda p: p.write_bytes(p.read_bytes() * 2) if p.suffix == ".mpg" else None

    tsrepair.prepare_sources([src])

    assert [c[-2] for c in scans.remuxes] == ["mpeg", "matroska"]
    assert stage.timeline_copy(str(src)) == str(cache.source_dir(src) / "timeline.mkv")
    assert not list(cache.source_dir(src).glob("timeline.*.part.*"))


class _Stream(NamedTuple):
    type: str


def _packet(kind: str, dts: float | None, pts: float | None, length: float):
    """A packet as PyAV gives it, its times in ms."""
    return SimpleNamespace(stream=_Stream(kind), stream_index=0 if kind == "video" else 1,
                           dts=dts, pts=pts, time_base=Fraction(1, 1000), duration=length,
                           size=1, pos=None)  # fmt: skip


def _copy_packets(*, late_at: int | None = None, early_at: int | None = None, gap: float = 0.0,
                  back: float = 0.0, seconds: int = 20) -> list:  # fmt: skip
    """The packets of a ``seconds`` long copy at 25 fps with sound in 40 ms packets: picture
    ``late_at`` shown 100 s after it is decoded, ``early_at`` before; from 10 s on the picture
    is ``gap`` s later, the sound and picture ``back`` s earlier."""
    out = []
    for i in range(seconds * 25):
        t = i * 40 - (back * 1000 if i >= 250 else 0)
        v = t + (gap * 1000 if i >= 250 else 0)
        shown = v + 100_000 if i == late_at else v - 40 if i == early_at else v
        out += [_packet("video", v, shown, 40), _packet("audio", t, t, 40)]
    return out


@pytest.mark.parametrize(
    ("packets", "fault"),
    [
        (_copy_packets(), ""),
        (_copy_packets(gap=0.2), ""),
        (_copy_packets(late_at=300), "a picture decoded at 12.000 s is shown at 112.000 s"),
        (_copy_packets(early_at=300), "a picture decoded at 12.000 s is shown at 11.960 s"),
        (_copy_packets(seconds=100), "it plays 100.000 s, the recording 20.000 s"),
        (_copy_packets(back=5.0), "its timestamps still jump at 10.000 s"),
    ],
    ids=["right", "a gap within the slack", "shown late", "shown early", "80 s too long", "a jump"],
)
def test_the_check_of_a_copy_finds_a_wrong_time_or_length(packets, fault):
    """#2197: a copy counts only when each picture with both timestamps is shown at most 0.5 s
    after it is decoded (``-fflags +genpts`` stamped one 100 s late at a join ahead), its
    timestamps no longer jump, and it plays no longer than the recording with its jumps taken
    out, plus the slack (here 0.25 s)."""
    media = SimpleNamespace(demux=lambda: iter(packets))

    assert tsrepair.packets_fault(timing.walk(media), 20.0, 0.25) == fault


def test_the_slack_of_a_copy_holds_the_gap_ffmpeg_leaves_at_each_join():
    """ffmpeg moves every stream at a join by the jump of the first one there: the picture of a
    real join jumped 98 ms less than its sound, so the copy plays that much longer; with no map
    the slack is the joins and two frames."""
    jumps = {"video": timing.Jump(31.0245, 191.6184), "audio": timing.Jump(30.8148, 191.3112)}
    known = timing.TimingMap(
        tuple(
            timing.StreamTiming(i, k, 0.46, 222.0, (j,)) for i, (k, j) in enumerate(jumps.items())
        )
    )

    assert tsrepair.copy_slack(known, 1, 30.0) == pytest.approx(0.1 + 0.0975, abs=1e-4)
    assert tsrepair.copy_slack(None, 1, 30.0) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("source", "fps", "limit"),
    [(0.08, 25.0, 0.5), (1.0, 5.0, 1.2), (5.0, 1.0, 6.0), (9.5, 1.0, 10.0), (5.0, None, 5.0)],
    ids=["25 fps: at least 0.5 s", "5 fps", "1 fps", "at most 10 s", "fps not known"],
)
def test_a_copy_may_show_a_picture_as_late_as_its_recording_did_and_a_frame(source, fps, limit):
    """PR #2218 review: a stream's reorder delay is a number of frames (libx264's defaults: 5, so
    1.0 s at 5 fps and 5 s at 1 fps), so the limit is the recording's own, a frame on (a
    Matroska copy rounds to the millisecond); over 10 s a picture is one stamped from elsewhere,
    as the timing map takes it (#2198)."""
    assert tsrepair.reorder_limit(source, fps) == pytest.approx(limit)


def test_the_reorder_of_a_recording_leaves_out_a_picture_stamped_from_across_a_join():
    """#2198: a picture of the recording shown 100 s after it is decoded was stamped from across
    a join; it does not raise the limit its copy is held to."""
    late = [5000] * 20 + [100_000] + [3000] * 20
    packets = [_packet("video", i * 1000, i * 1000 + d, 1000) for i, d in enumerate(late)]
    media = SimpleNamespace(demux=lambda video=None: iter(packets))

    assert tsrepair.source_reorder(media) == pytest.approx(5.0)


def _late_packets(late: float) -> list:
    """The packets of a 100 s copy at 1 fps whose picture 50 is shown ``late`` s after its
    decoding time, the others 5 s after it (libx264's 5 frames)."""
    out = []
    for i in range(100):
        t = i * 1000
        out += [_packet("video", t, t + (late * 1000 if i == 50 else 5000), 1000)]
        out += [_packet("audio", t, t, 1000)]
    return out


@pytest.mark.parametrize(
    ("late", "fault"),
    [
        (5.0, ""),
        (6.0, ""),
        (8.0, "a picture decoded at 50.000 s is shown at 58.000 s"),
        (100.0, "a picture decoded at 50.000 s is shown at 150.000 s"),
        (101.76, "a picture decoded at 50.000 s is shown at 151.760 s"),
    ],
    ids=[
        "as the recording",
        "at the limit",
        "3 frames over it",
        "a jump of 100 s",
        "the real join's 101.76 s",
    ],
)
def test_a_copy_at_a_low_frame_rate_keeps_its_reorder_delay(late, fault):
    """A copy of a 1 fps recording whose pictures are shown 5 s after they are decoded may show
    one 6 s after it; one stamped by the size of a jump (as ``-fflags +genpts`` stamped one,
    101.76 s in a real recording) is still a fault, also when the recording had such a stray
    picture (:func:`tsrepair.source_reorder` leaves it out)."""
    media = SimpleNamespace(demux=lambda: iter(_late_packets(late)))

    got = tsrepair.packets_fault(timing.walk(media), 106.0, 3.0, tsrepair.reorder_limit(5.0, 1.0))

    assert got == fault


@pytest.mark.parametrize(
    ("kinds", "fault"),
    [
        (("video", "audio"), ""),
        (("video", "audio", "audio"), "the copy has 1 sound track, the recording 2"),
        (("video", "video", "audio"), "the copy has 1 picture stream, the recording 2"),
    ],
    ids=["the same streams", "a sound track fewer", "a picture stream fewer"],
)
def test_a_copy_with_a_stream_fewer_than_its_recording_is_wrong(kinds, fault):
    """PR #2218 review: a muxer can exit 0 having written a stream as another kind or as data
    (MPEG-PS: a second, HEVC picture as MP3; MPEG-TS: 24-bit LPCM as data): the copy's streams
    with packets are counted against those of the recording's timing map."""
    known = timing.TimingMap(
        tuple(timing.StreamTiming(i, k, 0.0, 20.0) for i, k in enumerate(kinds))
    )
    media = SimpleNamespace(demux=lambda: iter(_copy_packets()))

    assert tsrepair.packets_fault(timing.walk(media), 20.0, 0.25, 0.5, known) == fault


@pytest.mark.slow
@pytest.mark.parametrize("fps", [5, 1])
def test_a_joined_ts_at_a_low_frame_rate_with_b_frames_keeps_its_copy(scans, tmp_path, fps):
    """PR #2218 review: a joined 5 or 1 fps H.264 TS with libx264's default B-frames shows its
    pictures 1.0 or 5 s after they are decoded; its Matroska copy is right, and passes the
    check."""
    parts = []
    for i in (0, 1):
        out = tmp_path / f"{i}.ts"
        args = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
                f"testsrc2=s=96x54:r={fps}:d=10", "-f", "lavfi", "-i",
                "sine=frequency=440:sample_rate=48000:duration=10", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-c:a", "mp2", "-output_ts_offset", str(100 * i),
                str(out)]  # fmt: skip
        subprocess.run(args, check=True, timeout=120)
        parts.append(out)
    src = join_parts(tmp_path / "rec.ts", *parts)
    packets = ffmpeg_utils.ffprobe_json(src, entries="packet=pts,dts", streams="v:0")["packets"]
    late = max(int(p["pts"]) - int(p["dts"]) for p in packets if "pts" in p and "dts" in p)
    assert late / 90000 > 0.5  # over the fixed limit the check had

    tsrepair.prepare_sources([src])

    copy = cache.source_dir(src) / "timeline.mkv"
    assert stage.timeline_copy(str(src)) == str(copy)
    verdict = tsrepair.check(src)
    assert verdict is not None
    cdir = cache.source_dir(src)
    fault = tsrepair.copy_fault(copy, verdict, probe(src), cdir / timing.MAP_FILE, src)
    assert fault == ""


def test_a_copy_of_another_kind_that_cannot_be_removed_goes_later(
    media, scans, tmp_path, monkeypatch
):
    """PR #2218 review: an older copy of another kind open in another program (Windows) is not
    removed when the new copy is made; the new one is still the one listed and read, and the
    old one is removed by a later use, holding the copy's lock."""
    src = tmp_path / "rec.mpg"
    shutil.copyfile(media["ps"], src)
    verdict = tsrepair.check(src)
    assert verdict is not None
    cdir = cache.source_dir(src)
    old = cdir / "timeline.mkv"
    old.write_bytes(b"an older copy")
    unlink = Path.unlink

    def busy(path, missing_ok=False):
        if path == old:
            raise PermissionError(13, "in use", str(path))
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", busy)
    new = tsrepair.ensure_copy(src, verdict)

    assert new == cdir / "timeline.mpg"
    assert old.exists()
    assert stage.timeline_copy(str(src)) == str(new)
    monkeypatch.setattr(Path, "unlink", unlink)
    scans.calls.clear()

    assert tsrepair.ensure_copy(src, verdict) == new
    assert not old.exists()
    assert not scans.calls


# --- clips refused after the first join of a recording without its copy (#2197) ---------------


def _first_join(src: Path) -> float:
    """Where ``src``'s first join is on its clips' clock: the earliest first jump of its timing
    map, from the file's start (the probe's start time)."""
    known = timing.read(src)
    assert all(j.size > 0 for s in known.streams for j in s.jumps)  # ahead: no time twice
    with stage.unrepaired():
        start = probe(src).fstart
    return min(s.jumps[0].before for s in known.streams if s.jumps) - start


def test_no_clip_is_refused_without_a_copy_to_make_or_with_one_made(media, scans, tmp_path):
    never = tmp_path / "never.ts"
    shutil.copyfile(media["back"], never)

    assert tsrepair.prepare_sources([media["normal"], media["back"], media["mp4"]])

    assert tsrepair.refused_from(media["normal"]) is None  # needs no copy
    assert tsrepair.refused_from(media["mp4"]) is None  # never judged
    assert tsrepair.refused_from(never) is None
    assert tsrepair.refused_from(media["back"]) is None  # a usable copy


@pytest.mark.parametrize("then", ["ffmpeg", "check"], ids=["ffmpeg fails", "fails its check"])
def test_a_copy_that_cannot_be_made_refuses_clips_from_the_first_join_in_any_later_process(
    media, scans, monkeypatch, tmp_path, then
):
    """#2197: no copy (ffmpeg failed, or the copy failed its check) is saved with the verdict:
    the first join on the clips' clock and why. Another process reads it without any ffmpeg;
    its next run tries the copy again, and the copy it makes lifts the refusal."""
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["ahead"], src)
    if then == "ffmpeg":
        scans.fail = FFmpegError("Can't write packet with unknown timestamp")
    else:  # written twice over: its timestamps still jump
        scans.after = lambda part: part.write_bytes(part.read_bytes() * 2)

    assert tsrepair.prepare_sources([src]) == {}

    at = _first_join(src)
    assert 0 < at < probe(src).duration  # inside the part the file says it has
    found = tsrepair.refusal(src)
    assert found is not None
    assert found.from_s == pytest.approx(at, abs=1e-6)
    want = {"ffmpeg": "ffmpeg failed: Can't write packet", "check": "the copy was wrong: its "}
    assert found.why.startswith(want[then])
    # a new process (the UI server): read from the saved verdict, no ffmpeg or ffprobe run
    from cutpoint import state  # noqa: PLC0415

    state.reset_state()
    stage.reload_stage_index()
    with monkeypatch.context() as m:
        m.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail(f"a process ran: {a}"))
        m.setattr(subprocess, "run", lambda *a, **kw: pytest.fail(f"a process ran: {a}"))
        m.setattr(av, "open", lambda *a, **kw: pytest.fail("a file was read"))
        assert tsrepair.refused_from(src) == pytest.approx(at, abs=1e-6)
    # its next run makes the copy: nothing is refused any more
    scans.fail, scans.after = None, None
    assert tsrepair.prepare_sources([src])
    assert tsrepair.refused_from(src) is None


def test_the_first_join_is_named_in_the_warning_and_without_a_timing_map_all_is_refused(
    media, scans, monkeypatch, tmp_path
):
    """Without a timing map where the first join is cannot be read: every clip of the recording
    is refused (the owner's choice), and the warning names no time."""
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["ahead"], src)
    scans.fail = FFmpegError("boom")
    runs = [jsonout.Result("test"), jsonout.Result("test")]
    at = 0.0
    for i, result in enumerate(runs):
        monkeypatch.setattr(jsonout, "_active", result)
        tsrepair._FAILED.clear()  # a later run
        if i:
            at = _first_join(src)
            (cache.source_dir(src) / timing.MAP_FILE).unlink()
        assert tsrepair.prepare_sources([src]) == {}

    first, second = (r.warnings[0]["message"] for r in runs)
    assert first.endswith(
        f"footage after the first join may be left out or wrong, and no clip that reaches that "
        f"join (at {at:.2f} s) is exported"
    )
    assert second.endswith(
        "footage after the first join may be left out or wrong, and where that join is could not "
        "be read, so no clip of it is exported"
    )
    assert tsrepair.refusal(src) == tsrepair.Refusal(0.0, "ffmpeg failed: boom", known=False)
    assert tsrepair.refused_from(src) == 0.0


@pytest.mark.parametrize(
    "refused, at",
    [(None, None), ("late", None), ({"why": "boom"}, 0.0), ({"from_s": "3.8"}, 0.0),
     ({"from_s": True}, 0.0)],
    ids=["none", "not a dict", "no time", "a string", "a bool"],
)  # fmt: skip
def test_a_verdict_saved_before_refusals_or_damaged_does_not_crash(media, scans, refused, at):
    """One saved before refusals refuses nothing; a refusal without a readable time, all."""
    src = media["back"]
    verdict = tsrepair.check(src)
    assert verdict is not None
    data = verdict.to_json() if refused is None else {**verdict.to_json(), "refused": refused}
    cache.save_json(cache.source_dir(src) / tsrepair.TIMELINE_FILE, data)

    assert tsrepair.refused_from(src) == at


def _no_copy_project(media, scans, tmp_path, labels: list[str]) -> tuple[Path, Path, Path]:
    """``(recording, project, segments file)``: the joined recording of ``media`` whose stream
    copy fails (its second part 30 s ahead), and segments of it: early (before its first
    join), across it and late."""
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["ahead"], src)
    scans.fail = FFmpegError("boom")
    project = tmp_path / "proj"
    project.mkdir()
    hl = {"style": "funny", "candidates": [], "sources": [{"path": str(src), "duration": 8.0}]}
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    ranges = {"early": (0.5, 2.5), "across": (3.0, 4.0), "late": (5.0, 7.0)}
    segments = [{"source": str(src), "start": ranges[n][0], "end": ranges[n][1], "label": n}
                for n in labels]  # fmt: skip
    seg = tmp_path / "segments.json"
    seg.write_text(json.dumps(segments), encoding="utf-8")
    return src, project, seg


def test_clips_after_the_first_join_of_a_recording_without_its_copy_are_refused(
    media, scans, home, tmp_path, monkeypatch, capsys
):
    """#2197: a joined recording whose stream copy fails was read as it is, and its clips after
    the first join stopped short or failed as outside it (a jump back), or froze with silent or
    unrelated sound (ahead), with no error. A clip before the join is exported; one across it or
    after it is refused, named in a ``clip_after_join_refused`` warning, and no file is
    written for it."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src, project, seg = _no_copy_project(media, scans, tmp_path, ["early", "across", "late"])

    code = cli.main(["clips", str(project), "--segments", str(seg), "--json"])

    envelope = json.loads(capsys.readouterr().out)
    assert code == 0, envelope["error"]
    refused = [w for w in envelope["warnings"] if w["code"] == "clip_after_join_refused"]
    names = ["002_across.mp4", "003_late.mp4"]
    assert [w["message"].split(":")[0] for w in refused] == [f"Refused {n}" for n in names]
    assert all(w["files"] == [str(src)] for w in refused)
    assert f"first join of rec.ts (at {_first_join(src):.2f} s)" in refused[0]["message"]
    assert "could be made (ffmpeg failed: boom)" in refused[0]["message"]
    assert "timeline_remux_failed" in [w["code"] for w in envelope["warnings"]]
    assert sorted(p.name for p in (project / "clips").glob("*.mp4")) == ["001_early.mp4"]
    assert envelope["outputs"]["count"] == 1


def test_a_run_whose_every_clip_is_refused_stops_and_keeps_the_clips_folder(
    media, scans, home, tmp_path, monkeypatch, capsys
):
    """The owner's choice: when every clip is refused the run fails with that reason (the
    warnings with it), and an existing clips folder stays as it was, also with ``--force``;
    ``assemble <project>`` stops there too, with no final video."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src, project, seg = _no_copy_project(media, scans, tmp_path, ["across", "late"])
    old = project / "clips"
    old.mkdir()
    (old / "001_old.mp4").write_bytes(b"an earlier clip")
    (old / "manifest.json").write_text('{"clips": []}', encoding="utf-8")
    before = {p.name: p.read_bytes() for p in old.iterdir()}

    code = cli.main(["clips", str(project), "--segments", str(seg), "--force", "--json"])

    envelope = json.loads(capsys.readouterr().out)
    assert code == 1
    assert envelope["error"]["message"].startswith(
        "No clip could be exported: all 2 clip(s) reach the first join of a recording that got "
        "no correct stream copy (rec.ts; see the clip_after_join_refused warnings)"
    )
    refused = [w for w in envelope["warnings"] if w["code"] == "clip_after_join_refused"]
    assert [w["files"] for w in refused] == [[str(src)], [str(src)]]
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before
    assert not [p for p in project.iterdir() if p.name.startswith(".clips")]
    with pytest.raises(ValueError, match="No clip could be exported"):
        assemble.assemble_project(project, selection=clips.Selection(segments=seg))
    assert not list(project.glob("*final*"))


@pytest.mark.parametrize(
    "jumps, want",
    [
        ([[[5.4, 35.4]]], (4.0, False)),  # ahead: from the join
        ([[[5.4, 1.4]]], (0.0, True)),  # back to the start: all of it
        ([[[21.4, 9.4]]], (8.0, True)),  # back to 8 s: from there
        ([[[5.4, 35.4], [39.4, 3.4]]], (2.0, True)),  # ahead, later back below the join
        ([[[5.4, 35.4], [39.4, 20.0]]], (4.0, False)),  # ahead, later back above it
        ([[[21.4, 9.4]], [[11.4, 41.4]]], (8.0, True)),  # the sound joins first: earliest
        ([[[21.4, 30.0]], [[25.4, 6.4]]], (5.0, True)),  # the sound's jump back counts too
    ],
    ids=["ahead", "back to start", "back to middle", "ahead then back below",
         "ahead then back above", "earliest over streams", "back in another stream"],
)  # fmt: skip
def test_clips_are_refused_from_the_first_time_that_occurs_again(
    tmp_path, monkeypatch, jumps, want
):
    """W1 (#2197): after a jump back the times before the join occur again after it, so a seek
    to one can land in the footage after the join: the refusal starts at the earliest time a
    later jump lands on below the first join (0: the whole recording), else at the join."""
    src = tmp_path / "rec.ts"
    src.write_bytes(b"x")
    streams = [
        {"index": i, "kind": "video" if i == 0 else "audio", "start": 1.4, "end": 60.0,
         "jumps": js}
        for i, js in enumerate(jumps)
    ]  # fmt: skip
    cdir = cache.source_dir(src)
    cache.save_json(cdir / timing.MAP_FILE, {"version": timing.VERSION, "streams": streams})
    monkeypatch.setattr(tsrepair, "probe", lambda p: media_info(p, duration=30.0, fstart=1.4))

    at, repeats = tsrepair.first_join(cdir, src) or (None, None)

    assert (at, repeats) == (pytest.approx(want[0]), want[1])


def test_a_refusal_holds_for_the_run_when_its_save_fails(media, scans, tmp_path, monkeypatch):
    """W3: the refusal was only in the saved verdict; with the cache disk full (what makes the
    copy fail) its save failed unseen and the clips after the join went out wrong. It holds
    for this run as well; a copy made later lifts it."""
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["ahead"], src)
    scans.fail = FFmpegError("No space left on device")
    real = cache.save_json

    def full(path, data, *a, **kw):
        if Path(path).name == tsrepair.TIMELINE_FILE and "refused" in data:
            raise OSError(28, "No space left on device")
        return real(path, data, *a, **kw)

    monkeypatch.setattr(cache, "save_json", full)
    assert tsrepair.prepare_sources([src]) == {}

    assert "refused" not in (cache.load_json(cache.source_dir(src) / tsrepair.TIMELINE_FILE) or {})
    assert tsrepair.refused_from(src) == pytest.approx(_first_join(src), abs=1e-6)
    tsrepair._FAILED.clear()  # a later try, in this process
    scans.fail = None
    assert tsrepair.prepare_sources([src])
    assert tsrepair.refused_from(src) is None


def _pieces(d: Path, again_at: float) -> Path:
    """Two 20 s pieces of numbered pictures (the first from 0, the second from 1000), joined:
    the second piece's times start ``again_at`` s into the first's, so from there they occur
    twice."""
    from _tsmedia import numbered  # noqa: PLC0415

    first = numbered(d / "p1.ts", 10, 20.0, "-g", "10")
    second = numbered(d / "p2.ts", 10, 20.0, "-g", "10", first=1000)
    if again_at:
        moved = d / "p2moved.ts"
        subprocess.run([find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(second), "-c", "copy",
                        "-output_ts_offset", str(again_at), "-f", "mpegts", str(moved)],
                       check=True, timeout=120)  # fmt: skip
        second = moved
    return join_parts(d / "rec.ts", first, second)


@pytest.mark.parametrize("again_at", [0.0, 8.0], ids=["starts over", "back to 8 s"])
def test_a_clip_before_a_jump_back_never_shows_the_footage_after_it(
    scans, home, tmp_path, monkeypatch, capsys, again_at
):
    """W1 (#2197): without its stream copy a recording whose second piece starts over was read
    as it is, and a clip before the join (15-18 s) was cut by timestamp: the seek landed in the
    second piece, which has the same times. Every clip is refused when the times start over;
    after a jump back to 8 s, a clip that ends before 8 s is exported with the first piece's
    pictures only, and one from 8 s on is refused."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = _pieces(tmp_path, again_at)
    scans.fail = FFmpegError("boom")
    project = tmp_path / "proj"
    project.mkdir()
    hl = {"style": "funny", "candidates": [], "sources": [{"path": str(src), "duration": 40.0}]}
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    segments = [{"source": str(src), "start": a, "end": b, "label": n}
                for n, a, b in [("early", 2.0, 6.0), ("late", 15.0, 18.0)]]  # fmt: skip
    seg = tmp_path / "segments.json"
    seg.write_text(json.dumps(segments), encoding="utf-8")

    code = cli.main(["clips", str(project), "--segments", str(seg), "--json"])

    envelope = json.loads(capsys.readouterr().out)
    refused = [w["message"] for w in envelope["warnings"] if w["code"] == "clip_after_join_refused"]
    if not again_at:
        assert code == 1
        assert envelope["error"]["message"].startswith("No clip could be exported: all 2 clip")
        assert refused[0].startswith(
            "Refused 001_early.mp4: the timestamps of rec.ts start over at its first join, so no "
            "place in it can be found reliably"
        )
        assert not list((project / "clips").glob("*.mp4"))  # none, if the folder is there at all
        return
    assert code == 0, envelope["error"]
    assert [m.split(":")[0] for m in refused] == ["Refused 002_late.mp4"]
    assert "whose timestamps from there on occur again after its first join" in refused[0]
    (clip,) = (project / "clips").glob("*.mp4")
    shown = numbers(clip)
    assert shown and max(shown) < 1000  # the first piece's pictures, none of the second's
    assert min(shown) >= 15 and max(shown) <= 65  # about 2-6 s of it
