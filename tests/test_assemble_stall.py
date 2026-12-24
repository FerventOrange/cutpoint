"""The stall watchdog on ``assemble``'s own ffmpeg runs (#2088, as the clip export has it): a
join that hangs is stopped, run once more, then stops the run with what to do.

The watched children are small Python programs (``sys.executable``) standing in for ffmpeg, as
in test_watchdog.py; the watchdog's constants are shrunk so a window is a second."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from conftest import media_info
from cutpoint import assemble, ffmpeg_utils, jsonout, procs, written
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import FFmpegStalled, VideoEncoder, Watch
from test_watchdog import BUSY

# Stalls (asleep, or busy past the cap) in its first {stalls} runs, the output half written;
# then writes the whole output, its last argument. ``-version`` (the build check) is answered.
STANDIN = """\
import pathlib, sys, time
if "-version" in sys.argv:
    sys.exit(print("ffmpeg version 7.1"))
def busy():
    t = time.process_time() + 30
    while time.process_time() < t: pass
count = pathlib.Path(sys.argv[1])
n = int(count.read_text()) if count.exists() else 0
count.write_text(str(n + 1))
if n < {stalls}:
    pathlib.Path(sys.argv[-1]).write_bytes(b"half")
    {wait}
pathlib.Path(sys.argv[-1]).write_bytes(b"joined")
"""
EARLIER = b"an earlier final"
# The stall window. A healthy stand-in is a fresh interpreter that has used no CPU until the
# machine schedules it, so on a loaded runner a short window judges it stalled. Only a
# stand-in that is not scheduled for a whole window can still be, so the window is wide (a
# stalled one, asleep, waits it out: the cost of this file's time).
STALL_S = 10


@pytest.fixture
def standin(monkeypatch, tmp_path):
    """Shrunk watchdog constants (as test_watchdog's ``spawned``), a :data:`STALL_S` stall window, the CPU
    encoder and clips that probe as 2 s long; ``install(stalls, wait)`` makes ffmpeg
    :data:`STANDIN` and returns the file that counts its runs."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "CPU_MIN_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "KILL_WAIT_S", 5.0)
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", str(STALL_S))
    monkeypatch.setattr(assemble, "probe", lambda p: media_info(Path(p), 2.0, fps=Fraction(25)))
    count = tmp_path / "runs.txt"

    def install(stalls: int, wait: str = "time.sleep(30)") -> Path:
        script = tmp_path / "ffmpeg_standin.py"
        script.write_text(STANDIN.format(stalls=stalls, wait=wait), encoding="utf-8")
        exe = [sys.executable, str(script), str(count)]
        monkeypatch.setattr(ffmpeg_utils, "_command", lambda _t, args: [*exe, *args])
        return count

    return install


def _quick_stall(monkeypatch) -> str:
    """The ``wait`` of a stand-in that is stopped after a second, not a stall window: busy
    past a shrunk cap (its CPU clock is the child's own, so a loaded machine only slows it).
    For the tests whose point is what follows a stop, not why it came."""
    monkeypatch.setattr(assemble, "CAP_MIN_S", 1.0)
    monkeypatch.setattr(assemble, "CAP_FACTOR", 0)
    return "busy()"


def _project(tmp_path: Path) -> Path:
    """A project folder (its finals are recorded) with two clips and an earlier final."""
    project = tmp_path / "proj"
    clips = project / "clips"
    clips.mkdir(parents=True)
    (project / "highlights.json").write_text("{}", encoding="utf-8")
    for name in ("001_a.mp4", "002_b.mp4"):
        (clips / name).write_bytes(b"clip")
    (project / "final.mp4").write_bytes(EARLIER)
    return project


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_a_join_whose_ffmpeg_stalls_once_is_run_again(standin, tmp_path, monkeypatch):
    count = standin(stalls=1)
    project = _project(tmp_path)
    records: list[Path] = []
    real = written.record
    monkeypatch.setattr(written, "record", lambda path, *a: records.append(path) or real(path, *a))
    with jsonout.run("assemble") as res:
        out = assemble.assemble(project / "clips")
    assert out.read_bytes() == b"joined"
    assert count.read_text() == "2"
    assert not [n for n in _names(project) if n.startswith(".final")]  # no part file
    assert records.count(out) == 1
    [warning] = res.warnings
    assert warning["code"] == "export_stalled"
    assert warning["message"].startswith(
        f"final.mp4: ffmpeg showed no CPU or disk activity for {STALL_S} s"
    )
    assert warning["message"].endswith("that step is run again (retried once)")
    assert warning["files"] == [str(out)]


@pytest.mark.parametrize(
    ("wait", "kind", "text"),
    [
        ("time.sleep(30)", "stall", f"{STALL_S} s without CPU or disk activity"),
        ("busy()", "cap", "over its time limit of 1 s"),  # a busy child past a shrunk cap
    ],
    ids=["stall", "cap"],
)
def test_a_join_whose_ffmpeg_stalls_twice_stops_and_leaves_the_final_as_it_was(
    standin, tmp_path, monkeypatch, wait, kind, text
):
    if kind == "cap":
        monkeypatch.setattr(assemble, "CAP_MIN_S", 1.0)
        monkeypatch.setattr(assemble, "CAP_FACTOR", 0)
        monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", "30")
    count = standin(stalls=2, wait=wait)
    project = _project(tmp_path)
    before = _names(project)
    with pytest.raises(FFmpegStalled, match="twice") as caught, jsonout.run("assemble") as res:
        assemble.assemble(project / "clips")
    assert caught.value.kind == kind and caught.value.final
    message = str(caught.value)
    assert message.startswith("ffmpeg stopped making progress twice while assembling final.mp4")
    assert text in message and f"{project / 'final.mp4'} is left as it was" in message
    assert f"If the clips folder ({project / 'clips'}) is on a network share" in message
    assert "output folder" not in message  # the final's default place
    assert ("CUTPOINT_STALL_TIMEOUT=600" in message) == (kind == "stall")
    assert count.read_text() == "2"
    assert (project / "final.mp4").read_bytes() == EARLIER
    assert _names(project) == before  # no part file, no record, no .srt
    assert [w["code"] for w in res.warnings] == ["export_stalled"]


def test_a_project_join_that_stalls_twice_removes_the_temporary_clips(
    standin, tmp_path, monkeypatch
):
    standin(stalls=2, wait=_quick_stall(monkeypatch))
    project = tmp_path / "proj"
    project.mkdir()

    def export(_project, *, out_dir, **_kw):
        out_dir.mkdir()
        for name in ("001_a.mp4", "002_b.mp4"):
            (out_dir / name).write_bytes(b"clip")

    monkeypatch.setattr(assemble, "export_clips", export)
    with pytest.raises(FFmpegStalled, match="twice") as caught:
        assemble.assemble_project(project)
    assert _names(project) == []
    message = str(caught.value)
    assert f"nothing was written to {project / 'final.mp4'}. " in message
    assert f"If the project folder ({project}) is on a network share" in message


def test_a_relative_clips_folder_in_the_default_layout_is_named_once_in_full(
    standin, tmp_path, monkeypatch
):
    """#2101 F6: ``cutpoint assemble clips`` in the project: the folder is named once, whole
    (``<project>/clips`` → ``<project>/final.mp4`` is one place, not two)."""
    standin(stalls=2, wait=_quick_stall(monkeypatch))
    project = _project(tmp_path).resolve()
    monkeypatch.chdir(project)
    with pytest.raises(FFmpegStalled, match="twice") as caught:
        assemble.assemble(Path("clips"))
    message = str(caught.value)
    assert f"{project / 'final.mp4'} is left as it was. " in message
    assert f"If the clips folder ({project / 'clips'}) is on a network share" in message
    assert "output folder" not in message
    assert (project / "final.mp4").read_bytes() == EARLIER


@pytest.mark.parametrize("case", ["clips-folder", "project", "out-elsewhere", "out-in-clips"])
def test_the_second_stall_names_the_folders_and_what_became_of_the_final(tmp_path, case):
    p = tmp_path.resolve() / "p"
    clips = p / (".assemble-tmp-ab12" if case == "project" else "clips")
    out = {
        "out-elsewhere": tmp_path.resolve() / "share" / "cut.mp4",
        "out-in-clips": clips / "final.mp4",
    }.get(case, p / "final.mp4")
    final = assemble._Final(out, clips, earlier=case == "clips-folder")
    err = FFmpegStalled("stalled", kind="stall", seconds=120.0)
    message = str(assemble._stalled_again(err, final))
    where = {
        "clips-folder": f"the clips folder ({clips})",
        "project": f"the project folder ({p})",  # the temporary clips are gone by then
        "out-elsewhere": f"the clips folder ({clips}) or the output folder ({out.parent})",
        "out-in-clips": f"the clips folder ({clips})",  # one folder
    }[case]
    kept = f"{out} is left as it was" if case == "clips-folder" else f"nothing was written to {out}"
    assert f"; {kept}. If {where} is on a network share" in message


def test_ctrl_c_while_a_stalled_join_is_killed_is_an_interrupt_not_a_retry(
    standin, tmp_path, monkeypatch
):
    """Ctrl+C in the wait after the kill: interrupted (exit 130), no second run, no part file."""
    count = standin(stalls=2, wait=_quick_stall(monkeypatch))
    real_kill = procs.ProcessTree.kill

    def kill(self):
        real_kill(self)
        proc = self.proc
        if "wait" not in vars(proc):

            def wait(*_a, **_kw):
                del proc.wait
                raise KeyboardInterrupt

            proc.wait = wait

    monkeypatch.setattr(procs.ProcessTree, "kill", kill)
    project = _project(tmp_path)
    before = _names(project)
    with pytest.raises(KeyboardInterrupt), jsonout.run("assemble") as res:
        assemble.assemble(project / "clips")
    assert count.read_text() == "1"
    assert res.warnings == []
    assert (project / "final.mp4").read_bytes() == EARLIER
    assert _names(project) == before


@pytest.mark.slow
def test_a_busy_loudness_analysis_that_writes_no_file_is_not_stopped(monkeypatch, tmp_path):
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "CPU_MIN_S", 0.05)
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", str(STALL_S))
    monkeypatch.setattr(assemble, "probe", lambda p: media_info(Path(p), 2.0))
    report = json.dumps({"input_i": "-20.0", "input_tp": "-3.0"})
    code = f"{BUSY.format(n=8)}\nimport sys; sys.stderr.write({report!r})"  # about 3 s
    monkeypatch.setattr(ffmpeg_utils, "_command", lambda _t, _args: [sys.executable, "-c", code])
    assert assemble.loudnorm_filter(tmp_path / "stage.mp4") == "volume=6.00dB"


# -- the commands, watched and not ---------------------------------------------------------


def _info(path: Path) -> ffmpeg_utils.MediaInfo:
    return media_info(path, 2.0, fps=Fraction(25), width=64, height=48)


def _join_runs(tmp_path: Path, path: str) -> None:
    files = [tmp_path / "001_a.mp4", tmp_path / "002_b.mp4"]
    infos = [_info(f) for f in files]
    out = tmp_path / ".final.part.mp4"
    if path == "cut-copy":
        assemble.concat_copy(files, out, infos)
    elif path == "cut-reencode":
        assemble.concat_reencode(files, infos, out)
    elif path == "fade-reencode":
        assemble.crossfade(files, infos, out, 0.24)
    elif path == "fade-copy":  # its pieces; the join of them is concat_copy's run
        p = assemble.VideoPackets(50, (0, 25), (0.0, 1.0), Fraction(1, 12800), "e", 2.0)
        assemble._extract_body(
            files[0], assemble.Body(0, 0, 25), p, Fraction(25), tmp_path / "0.mp4"
        )
        run_ = assemble.Run(0, 25, 1, 25)
        enc = VideoEncoder("cpu")
        assemble._encode_run(enc, files, infos, [p, p], run_, 0.24, tmp_path / "1.mp4")
    else:  # loudnorm: the analysis and the final's audio
        assemble.post_process(
            tmp_path / ".final.stage.mp4", tmp_path / "final.mp4", True, None, dst=out
        )


@pytest.mark.parametrize(
    "path", ["cut-copy", "cut-reencode", "fade-copy", "fade-reencode", "loudnorm"]
)
def test_stall_timeout_0_runs_the_same_commands_unwatched(monkeypatch, tmp_path, path):
    """``CUTPOINT_STALL_TIMEOUT=0``: the commands as before and no watch (and no probe for the
    analysis's time limit); the default watches each of them with the same command."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(assemble, "has_soxr", lambda: True)
    runs: dict[str, list[tuple[list[str], Watch | None]]] = {"0": [], "120": []}
    for_limit: dict[str, int] = {"0": 0, "120": 0}  # probes of loudnorm_filter (the limit)

    def probe(path):
        for_limit[value] += sys._getframe(1).f_code.co_name == "loudnorm_filter"
        return _info(path)

    monkeypatch.setattr(assemble, "probe", probe)

    def run(args, *, cwd=None, watch=None):
        runs[value].append((args, watch))
        if "segment" in args:
            for n in range(3):
                (cwd / args[-1].replace("%d", str(n))).write_bytes(b"x")
        return ""

    monkeypatch.setattr(assemble, "run", run)
    for value in runs:
        monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", value)
        _join_runs(tmp_path, path)
    assert for_limit == {"0": 0, "120": int(path == "loudnorm")}
    off, on = runs["0"], runs["120"]
    assert off and [a for a, _ in off] == [a for a, _ in on]
    assert all(w is None for _, w in off)
    assert all(w is not None and w.stall_s == 120.0 and w.cap_s == 600.0 for _, w in on)


@pytest.mark.parametrize(
    ("stalls", "codecs"),
    [(1, ["h264_nvenc", "libx264", "h264_nvenc"]), (2, ["h264_nvenc", "libx264"])],
    ids=["once", "twice"],
)
def test_a_stalled_gpu_join_is_retried_on_the_cpu_and_the_next_step_uses_the_gpu(
    monkeypatch, tmp_path, stalls, codecs
):
    """As for clips: an auto-chosen GPU encode's one retry is the CPU redo (the final's one
    retry); a stall blames only that step, the next encode of the final is on the GPU."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "auto")
    monkeypatch.setattr(ffmpeg_utils, "video_encoder", lambda: VideoEncoder("nvenc"))
    ran: list[str] = []

    def run(args, **_kw):
        ran.append(args[args.index("-c:v") + 1])
        if len(ran) <= stalls:
            raise FFmpegStalled("stalled", kind="stall", seconds=120.0)
        return ""

    monkeypatch.setattr(assemble, "run", run)
    files = [tmp_path / "001_a.mp4", tmp_path / "002_b.mp4"]
    infos = [_info(f) for f in files]
    with jsonout.run("assemble") as res, assemble._naming(tmp_path / "final.mp4", tmp_path):
        if stalls == 2:
            with pytest.raises(FFmpegStalled, match="twice"):
                assemble.crossfade(files, infos, tmp_path / "a.mp4", 0.24)
        else:
            for name in ("a.mp4", "b.mp4"):
                assemble.crossfade(files, infos, tmp_path / name, 0.24)
    assert ran == codecs
    [warning] = res.warnings
    assert warning["code"] == "export_stalled"
    assert warning["message"].endswith("run again on the CPU (libx264) (retried once)")


# -- one retry per final, and no slower join after a second stall --------------------------


@pytest.fixture
def fake_runs(monkeypatch, tmp_path):
    """``assemble.run`` replaced (watched by default): ``install(stall_at)`` makes the runs with
    those numbers (1 = the first) stall; the others write their output (``joined``) and pieces.
    Clips probe as 2 s long, ``001_a.mp4`` with 48 kHz audio, the others 44.1 kHz with
    ``mixed``. Returns the list of commands run."""
    monkeypatch.delenv("CUTPOINT_STALL_TIMEOUT", raising=False)
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(assemble, "has_soxr", lambda: True)
    calls: list[list[str]] = []

    def install(stall_at: set[int] | None = None, mixed: bool = False) -> list[list[str]]:
        def probe(path):
            rate = 48000 if not mixed or Path(path).name == "001_a.mp4" else 44100
            return media_info(Path(path), 2.0, fps=Fraction(25), sample_rate=rate)

        def run(args, *, cwd=None, watch=None):
            assert watch is not None
            calls.append(args)
            if stall_at is None or len(calls) in stall_at:
                raise FFmpegStalled("stalled", kind="stall", seconds=120.0)
            if "segment" in args:
                for n in range(3):
                    (cwd / args[-1].replace("%d", str(n))).write_bytes(b"x")
            elif args[-1] != "-":
                Path(args[-1]).write_bytes(b"joined")
            return json.dumps({"input_i": "-14.0", "input_tp": "-3.0"})

        monkeypatch.setattr(assemble, "probe", probe)
        monkeypatch.setattr(assemble, "run", run)
        return calls

    return install


def _fade_copy(monkeypatch) -> assemble.JoinOptions:
    """A fade join that takes crossfade_copy (two 50-frame clips, keyframes at 0 and 25) and
    never the full re-encode."""
    p = assemble.VideoPackets(50, (0, 25), (0.0, 1.0), Fraction(1, 12800), "e", 2.0)
    monkeypatch.setattr(assemble, "_why_no_copy", lambda *_a: None)
    monkeypatch.setattr(assemble, "_video_packets", lambda *_a: p)
    monkeypatch.setattr(assemble, "_piece_ok", lambda *_a, **_k: True)
    monkeypatch.setattr(assemble, "crossfade", lambda *_a, **_k: pytest.fail("full re-encode"))
    return assemble.JoinOptions(transition="fade", fade_dur=0.24)


def test_two_steps_of_one_final_that_stall_once_each_end_the_run(fake_runs, tmp_path):
    """#2101 F1: the retry is the final's: the join stalls once and works, then the loudness
    measurement stalls: the run stops, with one warning; the earlier final stays."""
    calls = fake_runs(stall_at={1, 3})
    project = _project(tmp_path)
    before = _names(project)
    options = assemble.JoinOptions(loudnorm=True)
    with (
        pytest.raises(FFmpegStalled, match="twice while assembling") as caught,
        jsonout.run("assemble") as res,
    ):
        assemble.assemble(project / "clips", join=options)
    assert caught.value.final and len(calls) == 3
    assert "-f" in calls[2] and calls[2][-1] == "-"  # the measurement
    assert [w["code"] for w in res.warnings] == ["export_stalled"]
    assert (project / "final.mp4").read_bytes() == EARLIER
    assert _names(project) == before


def test_a_piece_that_stalls_once_is_made_again_and_the_final_is_complete(
    fake_runs, tmp_path, monkeypatch
):
    join = _fade_copy(monkeypatch)
    calls = fake_runs(stall_at={1})
    project = _project(tmp_path)
    with jsonout.run("assemble") as res:
        out = assemble.assemble(project / "clips", join=join)
    assert "segment" in calls[0] and calls[1] == calls[0]  # the first piece, made again
    assert out.read_bytes() == b"joined"
    assert [w["code"] for w in res.warnings] == ["export_stalled"]
    assert not [n for n in _names(project) if n.startswith(".final")]  # no part, no .fadecopy


@pytest.mark.parametrize("join", ["cut-copy", "fade-copy"])
def test_a_second_stall_is_not_followed_by_the_slower_join(fake_runs, tmp_path, monkeypatch, join):
    """#2101 F2: a plain failure of these joins falls back to a re-encode (clips whose audio
    differs; crossfade_copy's full crossfade); a second stall ends the run instead."""
    monkeypatch.setattr(assemble, "concat_reencode", lambda *_a, **_k: pytest.fail("re-encode"))
    options = _fade_copy(monkeypatch) if join == "fade-copy" else assemble.JoinOptions()
    calls = fake_runs(mixed=join == "cut-copy")  # every run stalls
    project = _project(tmp_path)
    with pytest.raises(FFmpegStalled, match="twice"):
        assemble.assemble(project / "clips", join=options)
    assert len(calls) == 2
    assert not [n for n in _names(project) if n.startswith(".final")]  # no part, no .fadecopy


@pytest.mark.parametrize("error", [FFmpegError("ffprobe failed"), ValueError("N/A")])
def test_a_loudness_measurement_whose_length_cannot_be_read_runs_with_the_shortest_cap(
    monkeypatch, tmp_path, error
):
    """#2101 F4: the length is for the time limit only; a probe that fails never fails the run."""
    monkeypatch.delenv("CUTPOINT_STALL_TIMEOUT", raising=False)

    def probe(_path):
        raise error

    watches: list[Watch | None] = []
    report = json.dumps({"input_i": "-20.0", "input_tp": "-3.0"})
    monkeypatch.setattr(assemble, "probe", probe)
    monkeypatch.setattr(assemble, "run", lambda _a, *, cwd, watch: watches.append(watch) or report)
    assert assemble.loudnorm_filter(tmp_path / "stage.mp4") == "volume=6.00dB"
    assert watches == [Watch("stage.mp4", assemble.CAP_MIN_S, 120.0)]
