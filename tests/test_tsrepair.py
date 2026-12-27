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
from pathlib import Path

import av
import pytest

from _tsmedia import PART_S, join_parts, make_part
from conftest import StubTranscriber, ffmpeg_found
from cutpoint import analyze, cache, cli, clips, extend, jsonout, stage, timing, tsrepair, ui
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
        "ps": join_parts(d / "back.mpg", *mpg),
        "normal": a,
        "mp4": mp4,
    }


class Scans:
    """Counts the reads of a timing map (``scans``) and the ffmpeg runs of tsrepair, and lets a
    test make the next run fail."""

    def __init__(self, monkeypatch) -> None:
        self.calls: list[list[str]] = []
        self.scans: list[Path] = []
        self.fail: BaseException | None = None
        self._real = tsrepair.run_progress
        scan = timing.scan
        monkeypatch.setattr(
            timing, "scan", lambda p, name: (self.scans.append(p), scan(p, name))[1]
        )
        monkeypatch.setattr(tsrepair, "run_progress", self)

    def __call__(self, args, total, label, *rest, **kw):
        self.calls.append(list(args))
        if self.fail is not None:
            # as an ffmpeg killed halfway: a part of the output exists
            Path(args[-1]).write_bytes(b"half") if args[-1].endswith(".part.mkv") else None
            raise self.fail
        return self._real(args, total, label, *rest, **kw)

    @property
    def remuxes(self) -> list[list[str]]:
        return [c for c in self.calls if c[-1].endswith(".part.mkv")]


@pytest.fixture
def scans(monkeypatch) -> Scans:
    return Scans(monkeypatch)


def _copy_of(src: Path) -> Path:
    return cache.source_dir(src, create=False) / tsrepair.COPY_FILE


def _no_copy(src: Path) -> None:
    assert not _copy_of(src).exists()
    assert not list(cache.cache_root().glob("*/timeline.*part.mkv"))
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
    # every copy is Matroska so far: a change of kind edits these on purpose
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
    assert tsrepair.COPY_KINDS == (tsrepair.MATROSKA,)  # only the kind any copy is written as


@pytest.mark.parametrize("name", ["rec.ts", "rec.mpg", "rec.vob", "rec.m2ts"])
def test_a_new_copy_is_made_as_matroska_for_every_source(name):
    assert tsrepair.copy_kind(Path(name)) is tsrepair.MATROSKA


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
    "listed",
    [None, "timeline.mkv", "timeline.json", "timeline.ts", "timeline.mpg", "../other/timeline.mkv"],
)
def test_only_the_matroska_copy_of_a_sources_own_folder_is_kept(scans, tmp_path, listed):
    """The copy of the index entry (or, without one, of the source's own folder) counts only as
    the Matroska ``timeline.mkv`` of that folder: an entry naming another file of it
    (``timeline.ts``/``.mpg``: no copy is written as those yet) or another folder's copy is
    listed again as the folder's ``timeline.mkv``, with no remux."""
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

    if listed is None:
        assert stage.timeline_copy(str(src)) == str(copy)  # from its own folder
    else:
        assert tsrepair._registered(stage.stage_key(src), cdir, src.stat()) == (
            copy if listed == "timeline.mkv" else None
        )
    assert tsrepair.ensure_copy(src, verdict) == copy
    assert not scans.remuxes
    assert json.loads(index.read_text(encoding="utf-8"))[stage.stage_key(src)]["file"] == (
        f"{cdir.name}/timeline.mkv"
    )
    assert stage.timeline_copy(str(src)) == str(copy)


@pytest.mark.parametrize("stray", ["timeline.ts", "timeline.mpg"])
def test_a_stray_copy_of_a_kind_not_written_yet_is_not_read(media, scans, tmp_path, stray):
    """A ``timeline.ts``/``.mpg`` (no copy is written as those yet) is not the source's copy,
    even with the size its folder records: the source is read itself and gets a Matroska copy;
    the stray file stays (the reads so far were of a copy: nothing cut short to drop)."""
    src = tmp_path / "rec.ts"
    shutil.copyfile(media["back"], src)
    verdict = tsrepair.check(src)
    assert verdict is not None and verdict.remux
    cdir = cache.source_dir(src)
    (cdir / stray).write_bytes(b"")
    stored = json.loads((cdir / tsrepair.TIMELINE_FILE).read_text(encoding="utf-8"))
    (cdir / tsrepair.TIMELINE_FILE).write_text(
        json.dumps({**stored, "copy_size": 0}), encoding="utf-8"
    )
    _listed_in(cdir, None, src)

    assert stage.timeline_copy(str(src)) is None
    assert tsrepair.ensure_copy(src, verdict) == cdir / "timeline.mkv"
    assert len(scans.remuxes) == 1
    assert (cdir / "timeline.mkv").stat().st_size > 0
    assert (cdir / stray).exists()


def test_only_the_matroska_parts_are_cleaned_and_kept(tmp_path):
    """Of the parts of dead runs only ``.part.mkv`` ones are removed before a remux; a first copy
    drops what the folder holds of kinds no copy is written as yet, like any other file."""
    src = tmp_path / "rec.ts"
    src.write_bytes(b"src")
    cdir = cache.source_dir(src)
    names = ["timeline.mkv", f"timeline.{os.getpid()}.0a1b2c3d.part.mkv",
             "timeline.5000000000.0a1b2c3d.part.mkv", "timeline.ts", "timeline.mpg",
             "timeline.5000000000.0a1b2c3d.part.ts", "timeline.5000000000.0a1b2c3d.part.mpg",
             "scenes-v3.json"]  # fmt: skip
    for name in names:
        (cdir / name).write_bytes(b"x")

    def left() -> list[str]:
        return [n for n in names if (cdir / n).exists()]

    tsrepair._clean_parts(cdir)
    assert left() == [n for n in names if n != "timeline.5000000000.0a1b2c3d.part.mkv"]
    tsrepair._drop_stale_caches(cdir)
    assert left() == names[:2]
