"""The stall watchdog on ``assemble``'s own ffmpeg runs (#2088, as the clip export has it): a
join that hangs is stopped, run once more, then stops the run with what to do.

The watched children are small Python programs (``sys.executable``) standing in for ffmpeg, as
in test_watchdog.py; the watchdog's polling is shrunk, the stall window is ``STALL_S`` and the
quick stops come from a 1 s time limit."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from fractions import Fraction
from pathlib import Path

import pytest

from conftest import media_info
from cutpoint import assemble, encode, ffmpeg_utils, jsonout, procs, written
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import FFmpegStalled, VideoEncoder, Watch
from test_watchdog import (  # noqa: F401 - a fixture
    BUSY,
    WIDE_S,
    _counted,
    alive_from,
    spawned,
    started,
)

# Stalls (asleep, or busy past the cap) in its first {stalls} runs, the output half written;
# then writes the whole output, its last argument. ``-version`` (the build check) is answered.
# Its run number (0 first) is argument 1, counted by the test as it starts the run (``_counted``),
# not by the stand-in: a run killed before its first line ran counts too.
STANDIN = """\
import pathlib, sys, time
if "-version" in sys.argv:
    sys.exit(print("ffmpeg version 7.1"))
def busy():
    t = time.process_time() + 30
    while time.process_time() < t: pass
n = int(sys.argv[1])
if n < {stalls}:
    pathlib.Path(sys.argv[-1]).write_bytes(b"half")
    {wait}
pathlib.Path(sys.argv[-1]).write_bytes(b"joined")
"""
EARLIER = b"an earlier final"
# The stall window. A run that must work is read as alive (``alive_from``, ``started``), so a
# fresh interpreter slow to start on a loaded runner is never judged; only the idle ones are.
# Short, well under ffmpeg_utils.JUMP_S: a reading that comes late (the test's thread not run
# for JUMP_S) starts the window again, and a window as long as JUMP_S let one such gap carry an
# idle run past its 30 s sleep, unstopped (CI: one run, no warning).
STALL_S = 2


@pytest.fixture
def standin(monkeypatch, tmp_path, spawned):  # noqa: F811 - fixture
    """test_watchdog's ``spawned`` (shrunk watchdog constants, the children killed after), a
    :data:`STALL_S` stall window, the CPU encoder and clips that probe as 2 s long;
    ``install(stalls, wait)`` makes ffmpeg :data:`STANDIN`, whose runs after the stalled ones
    are read as alive, and returns the file that counts its runs (started, not finished)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", str(STALL_S))
    monkeypatch.setattr(assemble, "probe", lambda p: media_info(Path(p), 2.0, fps=Fraction(25)))
    count = tmp_path / "runs.txt"
    runs: list[subprocess.Popen] = []  # the counted ones: ``spawned`` has the build check too
    spawn = ffmpeg_utils._spawn

    def spawn_run(cmd, *args, **kwargs):
        proc = spawn(cmd, *args, **kwargs)
        if "-version" not in cmd:
            runs.append(proc)
        return proc

    monkeypatch.setattr(ffmpeg_utils, "_spawn", spawn_run)

    def install(stalls: int, wait: str = "time.sleep(30)") -> Path:
        script = tmp_path / "ffmpeg_standin.py"
        script.write_text(STANDIN.format(stalls=stalls, wait=wait), encoding="utf-8")
        exe = [sys.executable, str(script)]
        counted = _counted(count, exe)

        def command(tool, args):
            return [*exe, "-", *args] if "-version" in args else counted(tool, args)

        monkeypatch.setattr(ffmpeg_utils, "_command", command)
        alive_from(monkeypatch, runs, stalls)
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
    # a child that must NOT be stopped is judged by its real readings: the wider window
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", str(WIDE_S))
    monkeypatch.setattr(assemble, "probe", lambda p: media_info(Path(p), 2.0))
    report = json.dumps({"input_i": "-20.0", "input_tp": "-3.0"})
    start = started(monkeypatch, tmp_path)  # judged once its first line has run
    code = f"{start}{BUSY.format(n=8)}\nimport sys; sys.stderr.write({report!r})"  # about 3 s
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


# -- the measurements: the loudness of the final and the peak plan's, one retry per final ---------

SPEECH = [-30.0] * 50  # momentary loudness of the peak plan's measurement (5 s of speech)
BURST = [-30.0] * 40 + [-10.0] * 10
STALLED = FFmpegStalled("stalled", kind="stall", seconds=120.0)


class Peaks:
    """``assemble.clip_momentary`` replaced: ``stall(clip, chain)`` says whether a call
    stalls; every call is kept as ``(clip name, chain, watch)``."""

    def __init__(self, monkeypatch, stall=lambda _clip, _chain: False) -> None:
        self.calls: list[tuple[str, str, Watch | None]] = []
        self.stall = stall
        self.lock = threading.Lock()
        monkeypatch.setattr(assemble, "clip_momentary", self)
        monkeypatch.setattr(assemble, "baked_peaks", lambda _d, files: [False] * len(files))

    def __call__(self, src, _streams, chain="", *, watch=None):
        with self.lock:
            self.calls.append((src.name, chain, watch))
        if self.stall(src.name, chain):
            raise STALLED
        if chain:
            return [x - 4 for x in BURST]
        return BURST if src.name == "002_b.mp4" else SPEECH


def _measuring(monkeypatch, *, stalls: int | None = 1) -> list[Watch | None]:
    """``assemble.measure_loudness`` replaced: its first ``stalls`` calls stall (None: all);
    returns the watches it was given."""
    watches: list[Watch | None] = []

    def measure(_path, *, watch=None):
        watches.append(watch)
        if stalls is None or len(watches) <= stalls:
            raise STALLED
        return -14.0, -3.0

    monkeypatch.setattr(assemble, "measure_loudness", measure)
    return watches


def test_a_loudness_measurement_that_stalls_once_is_run_again_and_the_final_is_complete(
    fake_runs, tmp_path, monkeypatch
):
    fake_runs(stall_at=set())
    watches = _measuring(monkeypatch)
    project = _project(tmp_path)
    with jsonout.run("assemble") as res:
        out = assemble.assemble(project / "clips", join=assemble.JoinOptions(loudnorm=True))
    assert out.read_bytes() == b"joined"
    assert watches == [Watch("final.mp4", 600.0, 120.0)] * 2
    [warning] = res.warnings
    assert warning["code"] == "export_stalled" and warning["files"] == [str(out)]
    assert warning["message"].startswith("final.mp4: ffmpeg showed no CPU or disk activity")
    assert warning["message"].endswith("that step is run again (retried once)")
    assert not [n for n in _names(project) if n.startswith(".final")]


def test_a_join_and_a_later_loudness_measurement_that_stall_end_the_run(
    fake_runs, tmp_path, monkeypatch
):
    """One retry per final: the join stalled and was run again, so the measurement's stall is
    the second: one warning, the earlier final as it was, nothing left."""
    fake_runs(stall_at={1})
    watches = _measuring(monkeypatch, stalls=None)
    project = _project(tmp_path)
    before = _names(project)
    with (
        pytest.raises(FFmpegStalled, match=r"twice while assembling final\.mp4") as caught,
        jsonout.run("assemble") as res,
    ):
        assemble.assemble(project / "clips", join=assemble.JoinOptions(loudnorm=True))
    assert caught.value.final and len(watches) == 1
    assert f"{project / 'final.mp4'} is left as it was" in str(caught.value)
    assert [w["code"] for w in res.warnings] == ["export_stalled"]
    assert (project / "final.mp4").read_bytes() == EARLIER
    assert _names(project) == before


def test_ctrl_c_in_a_loudness_measurement_is_an_interrupt(fake_runs, tmp_path, monkeypatch):
    fake_runs(stall_at=set())

    def interrupted(*_a, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(assemble, "measure_loudness", interrupted)
    project = _project(tmp_path)
    before = _names(project)
    with pytest.raises(KeyboardInterrupt), jsonout.run("assemble") as res:
        assemble.assemble(project / "clips", join=assemble.JoinOptions(loudnorm=True))
    assert res.warnings == []
    assert (project / "final.mp4").read_bytes() == EARLIER
    assert _names(project) == before


def test_a_peak_measurement_that_stalls_once_warns_naming_the_final_and_the_run_completes(
    fake_runs, tmp_path, monkeypatch
):
    """The peak plan runs in the final's context: the warning names final.mp4, not a clip."""
    fake_runs(stall_at=set())
    stalled: list[str] = []  # the first measurement stalls, whichever clip it is

    def stall(clip, chain):
        if chain or stalled:
            return False
        stalled.append(clip)
        return True

    peaks = Peaks(monkeypatch, stall)
    monkeypatch.setattr(assemble, "measure_loudness", lambda _p, *, watch=None: (-14.0, -3.0))
    project = _project(tmp_path)
    with jsonout.run("assemble") as res:
        out = assemble.assemble(
            project / "clips", join=assemble.JoinOptions(compress_peaks="light")
        )
    assert out.read_bytes() == b"joined"
    assert all(w == Watch(n, 600.0, 120.0) for n, _c, w in peaks.calls)
    [warning] = res.warnings
    assert warning["code"] == "export_stalled" and warning["files"] == [str(out)]
    assert warning["message"].startswith("final.mp4: ffmpeg ")


def test_two_peak_measurements_that_stall_together_get_one_retry_then_the_error(
    fake_runs, tmp_path, monkeypatch
):
    """The measurements run in threads, which do not inherit the final: both stall at the same
    moment (a barrier), one claims the final's retry, the other ends the run. The first read of
    the retry flag waits until the other thread asks for the final's lock or reads the flag too:
    only the lock keeps both from reading it unset; without it, two warnings and no error. The
    second read waits until the retry has started: else the error it leads to, kept in the
    final, can stop that retry before its measurement (2 calls, not 3; seen under load)."""
    fake_runs(stall_at=set())
    barrier = threading.Barrier(2, timeout=10)
    seam = threading.Condition()  # guards the counts below; waits are 10 s at most
    asked = reads = 0  # threads that asked for the final's lock, reads of the retry flag
    retrying = False

    def until(ready, what):
        if not seam.wait_for(ready, timeout=10):
            raise AssertionError(f"waited 10 s for {what}")

    class Asked:
        """The final's lock, counting the threads that ask for it before they block on it."""

        def __init__(self) -> None:
            self.lock = threading.Lock()

        def __enter__(self):
            nonlocal asked
            with seam:
                asked += 1
                seam.notify_all()
            return self.lock.__enter__()

        def __exit__(self, *exc):
            return self.lock.__exit__(*exc)

    class Racing(assemble._Final):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.lock = Asked()

        def __getattribute__(self, name):
            nonlocal reads
            value = super().__getattribute__(name)
            if name == "retried":  # read first, then wait
                with seam:
                    reads += 1
                    seam.notify_all()
                    if reads == 1:  # the other thread is blocked on the lock, or read it too
                        until(lambda: asked >= 2 or reads >= 2, "the other thread")
                    elif reads == 2:
                        until(lambda: retrying, "the retry")
            return value

    monkeypatch.setattr(assemble, "_Final", Racing)
    seen: set[str] = set()
    retried_clips: list[str] = []

    def stall(clip, chain):
        nonlocal retrying
        if chain or clip in seen:
            with seam:
                retrying = True  # first: the other thread goes on, whatever is asserted below
                seam.notify_all()
            if not chain:  # a clip's second run is the final's retry
                assert not retried_clips, (
                    f"a second retry ({clip}): the final's retry was claimed twice"
                )
                retried_clips.append(clip)
            return False
        seen.add(clip)
        barrier.wait()
        return True

    peaks = Peaks(monkeypatch, stall)
    project = _project(tmp_path)
    before = _names(project)
    with (
        pytest.raises(FFmpegStalled, match=r"twice while assembling final\.mp4") as caught,
        jsonout.run("assemble") as res,
    ):
        assemble.assemble(project / "clips", join=assemble.JoinOptions(compress_peaks="light"))
    assert caught.value.final
    assert len(peaks.calls) == 3  # both clips, and the one retry
    assert [w["code"] for w in res.warnings] == ["export_stalled"]
    assert (project / "final.mp4").read_bytes() == EARLIER
    assert _names(project) == before


def test_after_the_final_stalled_twice_no_queued_measurement_starts_ffmpeg(monkeypatch, tmp_path):
    """The peak plan's queue is not worked off after the run is over: on a stalled share each
    measurement would wait a full stall window before it raised. The two running (2 workers)
    stall together; the other four clips start nothing."""
    monkeypatch.delenv("CUTPOINT_STALL_TIMEOUT", raising=False)
    monkeypatch.setattr(encode, "MEASURE_WORKERS", 2)
    barrier = threading.Barrier(2, timeout=10)

    def stall(_clip, _chain):
        barrier.wait()
        return True

    peaks = Peaks(monkeypatch, stall)
    files = [tmp_path / f"{n:03d}.mp4" for n in range(6)]
    infos = [_info(f) for f in files]
    final = tmp_path / "final.mp4"
    with (
        jsonout.run("assemble"),
        assemble._naming(final, tmp_path),
        pytest.raises(FFmpegStalled, match="twice") as caught,
    ):
        assemble._FINAL.get().retried = True  # the retry is spent: the next stall ends the run
        assemble.peak_filters(tmp_path, files, infos, "light")
    assert caught.value.final
    assert sorted(c[0] for c in peaks.calls) == ["000.mp4", "001.mp4"]  # none after the error


def test_the_concat_script_is_hidden_with_one_dot_like_the_graph_script(monkeypatch, tmp_path):
    """The listing of a stream-copied join is ``.final.part.concat.txt`` (``.final.stage…``
    when staged), as ``known-limits.md`` names it, not ``..final.part.concat.txt``."""
    names: list[str] = []

    def run(args, **_kw):
        if "concat" in args:
            names.append(Path(args[args.index("-i") + 1]).name)
        return ""

    monkeypatch.setattr(assemble, "run", run)
    files = [tmp_path / "001_a.mp4", tmp_path / "002_b.mp4"]
    infos = [_info(f) for f in files]
    for stem in ("part", "stage"):
        assemble.concat_copy(files, tmp_path / f".final.{stem}.mp4", infos)
    assert names == [".final.part.concat.txt", ".final.stage.concat.txt"]


def test_stall_timeout_0_runs_the_measurements_with_the_same_commands_and_no_watch(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(assemble, "has_soxr", lambda: True)
    monkeypatch.setattr(assemble, "run", lambda *_a, **_kw: "")
    monkeypatch.setattr(assemble, "baked_peaks", lambda _d, files: [False] * len(files))
    seen: dict[str, list[tuple[list[str], Watch | None]]] = {"0": [], "120": []}
    for_limit = {"0": 0, "120": 0}  # probes of the measurement's length

    def probe(path):
        for_limit[value] += sys._getframe(1).f_code.co_name == "_stage_length"
        return _info(path)

    def run(args, *, watch=None, **_kw):
        seen[value].append((args, watch))
        raise FFmpegError("stop")

    monkeypatch.setattr(assemble, "probe", probe)
    monkeypatch.setattr(ffmpeg_utils, "run", run)
    clip = tmp_path / "001_a.mp4"
    for value in seen:
        monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", value)
        with pytest.raises(FFmpegError, match="stop"):
            assemble.normalize_with_ceiling(
                tmp_path / ".stage.mp4", tmp_path / "final.mp4", None, loudnorm=False
            )
        with pytest.raises(FFmpegError, match="stop"):
            assemble.peak_filters(tmp_path, [clip], [_info(clip)], "light")
    assert for_limit == {"0": 0, "120": 1}
    off, on = seen["0"], seen["120"]
    assert len(off) == 2 and [a for a, _ in off] == [a for a, _ in on]
    assert all(w is None for _, w in off)
    assert [w for _, w in on] == [
        Watch("final.mp4", 600.0, 120.0),
        Watch("001_a.mp4", 600.0, 120.0),
    ]
