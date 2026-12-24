"""Insta360 SDK wrapper: output parsing, argument validation, discovery, process handling.

Everything here uses minimal SYNTHETIC strings (one marker per case, built from the
parser's own constants), not SDK output; the real SDK is never needed.
``run_sdk`` / ``_stitch_one`` / ``probe_sdk`` run a tiny fake child
(``sys.executable`` + a script written below). ``stitch._verify`` (ffprobe based)
is monkeypatched so no ffmpeg is required.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import remap, set_config, write
from cutpoint import paths, procs
from cutpoint.pano import cli as pano_cli
from cutpoint.pano import project, stitch, x3
from cutpoint.pano.x3 import X3Clip
from pano_helpers import x3clip


def _cannot_exec(cmd, *args, **kwargs):
    """``subprocess.Popen`` for a program that is not there; spawns nothing."""
    raise FileNotFoundError(2, "No such file or directory", str(cmd[0]))


# --------------------------------------------------------------------------- synthetic output
P = stitch.PROGRESS_KEY


def _pct(n: int) -> str:
    return f"{P} = {n}%"


def _feature_block(**features: str) -> str:
    body = "".join(f"  {k}: {v}\n" for k, v in features.items())
    return f"{stitch.FEATURES_MARKER}\n{body}{stitch.BLOCK_END}\n"


def _result(text: str) -> stitch.SdkResult:
    return stitch.parse_sdk_output(text)


def _done(**features: str) -> stitch.SdkResult:
    """A finished run (progress 100) with the given feature statuses."""
    return stitch.SdkResult(progress=100, features=dict(features))


# --------------------------------------------------------------------------- parsing


class TestParseExportSummary:
    def test_pairs(self):
        got = stitch.parse_export_summary(f"{stitch.EXPORT_MARKER} A:1 | B:x:y | C:")
        assert got == {"A": "1", "B": "x:y", "C": ""}


class TestParseSdkOutput:
    @pytest.mark.parametrize(
        "text, progress, finished",
        [
            (f"{_pct(0)}\r{_pct(50)}\r{_pct(100)}\n", 100, True),
            (f"{_pct(10)}\r{_pct(63)}\n", 63, False),  # stops before 100
            (f"{_pct(80)}\n{_pct(20)}\n", 80, False),  # the maximum, not the last
            (f"{P}=42 %", 42, False),  # spacing variant
        ],
    )
    def test_progress(self, text, progress, finished):
        res = _result(text)
        assert res.progress == progress and res.finished is finished
        assert res.errors == []

    def test_end_marker(self):
        res = _result(f"{stitch.END_MARKER}\n")
        assert res.progress == -1 and not res.finished
        assert res.errors == [] and res.cost_s is None

    def test_cr_separated_progress_gives_separate_lines(self):
        res = _result(f"{_pct(10)}\r{_pct(20)}\r{_pct(30)}\r")
        assert res.lines == [_pct(10), _pct(20), _pct(30)]
        assert res.progress == 30

    def test_error_lines(self):
        res = _result("error: cannot open input\nERROR:  second one \n")
        assert res.errors == ["cannot open input", "second one"]

    def test_error_text_on_the_same_line_as_progress(self):
        res = _result(f"{_pct(5)} error: glued failure\n")
        assert res.progress == 5
        assert res.errors == ["glued failure"]

    def test_error_mid_line_is_not_an_error(self):
        assert _result("note: no error: here\n").errors == []

    def test_feature_status_values(self):
        text = _feature_block(a="ON", b="OFF", c="FAILED", x_y="3")
        assert _result(text).features == {"a": "ON", "b": "OFF", "c": "FAILED", "x_y": "3"}

    def test_feature_block_end_and_following_lines_parse_normally(self):
        res = _result(_feature_block(a="ON") + "error: late\n")
        assert res.features == {"a": "ON"}
        assert res.errors == ["late"]

    def test_feature_lookalike_outside_block_ignored(self):
        assert _result("a: ON\n").features == {}


# --------------------------------------------------------------------------- failure reasons
class TestRequestedFeatures:
    def test_normalised_and_deduplicated(self):
        args = [
            "-enable_flowstate",
            "-enable_Stitch-Fusion",
            "-enable_flowstate",
            "-bitrate",
            "1",
            "-stitch_type",
            "optflow",
            "-enable_h265_encoder",
        ]
        assert stitch.requested_features(args) == ["flowstate", "stitchfusion", "h265encoder"]


class TestFailureReasons:
    BIG = 5_000_000

    def _ok(self, **kw):
        res = _done(flowstate="ON", stitchfusion="ON", denoise="N/A", colorplus="OFF")
        args = {"returncode": 0, "requested": ["flowstate"], "output_bytes": self.BIG}
        args.update(kw)
        return stitch.failure_reasons(
            res, args["returncode"], args["requested"], args["output_bytes"]
        )

    def test_success_has_no_reasons(self):
        assert self._ok() == []

    def test_exit_zero_with_error_line_is_a_failure(self):
        res = _result(f"{_pct(100)}\nerror: encoder died\n")
        reasons = stitch.failure_reasons(res, 0, [], self.BIG)
        assert reasons == ["error: encoder died"]

    def test_incomplete_progress(self):
        res = _result(f"{_pct(40)}\n")
        reasons = stitch.failure_reasons(res, 0, [], self.BIG)
        assert reasons == ["stitch did not complete (progress 40%)"]
        reasons = stitch.failure_reasons(_result(""), 0, [], self.BIG)
        assert reasons == ["stitch did not complete (no progress)"]

    def test_killed(self):
        assert "process killed" in self._ok(returncode=None)

    def test_nonzero_exit_and_unsigned_windows_code(self):
        assert self._ok(returncode=3) == ["exit code 3 (bad arguments?)"]
        assert self._ok(returncode=2**32 - 2) == ["exit code -2 (0xFFFFFFFE) (bad arguments?)"]

    @pytest.mark.parametrize(
        "status, failed",
        [
            ("OFF", True),
            ("FAILED", True),
            ("failed (x)", True),
            ("0", True),
            ("3", True),
            ("1", False),
            ("N/A", False),
        ],
    )
    def test_feature_status(self, status, failed):
        reasons = stitch.failure_reasons(_done(a=status), 0, ["a"], self.BIG)
        assert bool(reasons) is failed

    def test_missing_and_tiny_output(self):
        assert self._ok(output_bytes=None) == ["no output file"]
        tiny = self._ok(output_bytes=10)
        assert len(tiny) == 1 and tiny[0].startswith("output only 10 bytes")


class TestFeaturesSummary:
    def test_hides_off_and_unknown_shows_the_rest(self):
        feats = {"a": "ON", "b": "OFF", "c": "0", "d": "-1", "e": "unknown", "f": " off "}
        assert stitch.features_summary(feats) == "a=ON"

    def test_numeric_codes_on_and_failed_are_shown(self):
        feats = {"a": "1", "b": "3", "c": "2", "d": "FAILED"}
        assert stitch.features_summary(feats) == "a=1, b=FAILED, c=2, d=FAILED"


class TestProgressThrottle:
    def test_throttle(self):
        t = stitch.ProgressThrottle(step=5, every_s=10)
        assert t.should_log(0, 0.0)
        assert not t.should_log(4, 1.0)  # under both thresholds
        assert t.should_log(5, 2.0)  # step reached
        assert not t.should_log(6, 5.0)
        assert t.should_log(7, 12.0)  # time reached
        assert not t.should_log(8, 12.5)
        assert t.should_log(100, 12.6)  # 100% always logs
        assert not t.should_log(100, 99.0)  # never repeats


# --------------------------------------------------------------------------- fake child
FAKE_SDK = r"""
import sys, time
mode, part, ready = sys.argv[1], sys.argv[2], sys.argv[3]
out = sys.stdout.buffer
def emit(text):
    out.write(text.encode("utf-8"))
    out.flush()

def pct(n):
    return f"{MARK['progress']} = {n}%"

def write_output(n=1_200_000):
    with open(part, "wb") as f:
        f.write(b"\0" * n)

sys.stderr.write("synthetic stderr line\n")
sys.stderr.flush()
if mode == "ok":
    emit(pct(0) + "\r" + pct(50) + "\r" + pct(100) + "\r\n")
    write_output()
    emit("synthetic log café 日本\n")
elif mode == "error":
    emit(pct(100) + "\r\n")
    write_output()
    emit("error: synthetic failure é\n")
elif mode == "version":
    emit("synthetic help\n" + MARK["version"] + " 9.8.7\n")
elif mode == "hang":
    emit(pct(12) + "\r\nSYNTHETIC-CAPTURED-LINE é\n")
    write_output(10)
    open(ready, "w").close()
    time.sleep(120)
"""

# Markers are injected from the parser's constants, not spelled out here.
FAKE_MARKERS = {
    "progress": stitch.PROGRESS_KEY,
    "version": stitch.VERSION_KEY,
}


class _GatedPopen(subprocess.Popen):
    """Popen whose first ``poll()`` waits until the fake child says it is ready.

    Makes the timeout / Ctrl-C tests deterministic without sleeping: by the time
    ``run_sdk`` starts to judge the child, its first output is already flushed.
    ``interrupt=True`` makes the poll loop's ``wait(timeout=0.5)`` raise
    ``KeyboardInterrupt``, as Ctrl-C would.
    """

    ready: Path
    interrupt = False

    def poll(self):
        if not type(self).ready.exists() and self.returncode is None:
            deadline = threading.Event()
            for _ in range(600):
                if type(self).ready.exists():
                    break
                deadline.wait(0.05)
        return super().poll()

    def wait(self, timeout=None):
        if type(self).interrupt and timeout == 0.5:
            type(self).interrupt = False
            raise KeyboardInterrupt
        return super().wait(timeout=timeout)


@pytest.fixture
def fake(tmp_path: Path):
    script = tmp_path / "fake_sdk.py"
    script.write_text(f"MARK = {json.dumps(FAKE_MARKERS)}\n{FAKE_SDK}", encoding="utf-8")
    ready = tmp_path / "ready.flag"

    def cmd(mode: str, part: Path, *extra: str) -> list[str]:
        # "-output <part>" as in a real command (the fake ignores it; the sidecar needs it)
        return [
            sys.executable,
            str(script),
            mode,
            str(part),
            str(ready),
            "-output",
            str(part),
            *extra,
        ]

    cmd.ready = ready  # type: ignore[attr-defined]
    return cmd


@pytest.fixture
def gated(monkeypatch: pytest.MonkeyPatch, fake):
    _GatedPopen.ready = fake.ready
    _GatedPopen.interrupt = False
    monkeypatch.setattr(stitch.subprocess, "Popen", _GatedPopen)
    yield _GatedPopen
    _GatedPopen.interrupt = False


class _StopChild:
    """Popen stand-in for the stop policy (#229); never sleeps. ``calls`` records wait/kill.

    The poll loop's first ``wait`` raises each of ``interrupts`` in turn; after that the
    child exits ``exits_after`` s into a ``wait`` (None: only when killed).
    """

    pid = 1

    def __init__(self, interrupts=(), exits_after=None) -> None:
        self.interrupts, self.exits_after = list(interrupts), exits_after
        self.returncode = None
        self.calls: list[tuple] = []
        self.stdout, self.stderr = io.StringIO("SYNTHETIC-CAPTURED-LINE\n"), io.StringIO("")

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.calls.append(("wait", timeout))
        if self.interrupts:
            raise self.interrupts.pop(0)
        if self.returncode is None:
            if self.exits_after is None or timeout < self.exits_after:
                raise subprocess.TimeoutExpired("sdk", timeout)
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.calls.append(("kill",))
        self.returncode = -9


@pytest.fixture
def stop_child(monkeypatch):
    # the grace as one wait: these pin the policy; its steps: tests/test_prompt_interrupt.py
    monkeypatch.setattr(procs, "STEP_S", float("inf"))

    def use(**kw) -> _StopChild:
        proc = _StopChild(**kw)
        monkeypatch.setattr(stitch.subprocess, "Popen", lambda *a, **k: proc)
        monkeypatch.setattr(stitch, "sdk_env", lambda exe: None)
        return proc

    return use


class TestStopPolicy:
    SOFT = ("wait", procs.SOFT_STOP_S)

    def test_interrupt_waits_for_the_child_to_exit_without_killing(self, stop_child):
        proc = stop_child(interrupts=[KeyboardInterrupt()], exits_after=procs.SOFT_STOP_S / 2)
        with pytest.raises(stitch.SdkInterrupted) as ei:
            stitch.run_sdk(["sdk"])
        assert ei.value.run.returncode is None  # an interrupted run has no exit code
        assert proc.calls[1:] == [self.SOFT]  # [0] is the poll loop's wait
        assert proc.returncode == 0

    def test_interrupt_kills_a_child_still_running_after_the_soft_wait(self, stop_child):
        proc = stop_child(interrupts=[KeyboardInterrupt()])
        with pytest.raises(stitch.SdkInterrupted):
            stitch.run_sdk(["sdk"])
        assert proc.calls[1:] == [self.SOFT, ("kill",), self.SOFT]

    def test_second_interrupt_during_the_soft_wait_kills_and_still_raises(self, stop_child):
        proc = stop_child(interrupts=[KeyboardInterrupt(), KeyboardInterrupt()])
        with pytest.raises(stitch.SdkInterrupted) as ei:
            stitch.run_sdk(["sdk"])
        assert proc.calls[1:] == [self.SOFT, ("kill",), self.SOFT]
        assert "SYNTHETIC-CAPTURED-LINE" in ei.value.run.stdout

    def test_timeout_kills_at_once_and_waits_the_short_bound(self, stop_child):
        proc = stop_child()
        run = stitch.run_sdk(["sdk"], timeout_s=-1)
        assert run.timed_out
        assert proc.calls == [("kill",), self.SOFT]


@pytest.fixture
def help_as(monkeypatch: pytest.MonkeyPatch, fake, tmp_path: Path):
    """Make ``probe_sdk``'s ``<exe> -help`` run the fake child in the given mode."""
    real_run = subprocess.run

    def use(mode: str) -> None:
        def run(cmd, **kw):
            assert list(cmd[1:]) == ["-help"]
            return real_run(fake(mode, tmp_path / "unused.mp4"), **kw)

        monkeypatch.setattr(stitch.subprocess, "run", run)

    return use


class TestProbeSdk:
    @pytest.mark.slow
    def test_version_line(self, help_as):
        help_as("version")
        got = stitch.probe_sdk(Path("sdk.exe"))
        assert got["runs"] is True and got["version"] == "9.8.7" and got["error"] is None
        assert isinstance(got["seconds"], float) and got["seconds"] >= 0

    @pytest.mark.slow
    def test_hang_times_out(self, help_as):
        help_as("hang")
        got = stitch.probe_sdk(Path("sdk.exe"), timeout_s=0.5)
        assert got["runs"] is False and got["version"] is None
        assert "timed out" in got["error"]
        assert got["seconds"] < 30

    def test_help_without_a_version_line_does_not_run(self, monkeypatch):
        out = SimpleNamespace(stdout="no version here", stderr="")
        monkeypatch.setattr(stitch.subprocess, "run", lambda *a, **k: out)
        got = stitch.probe_sdk(Path("sdk.exe"))
        assert got["runs"] is False and got["version"] is None and got["error"]

    def test_missing_exe(self, tmp_path, monkeypatch):
        monkeypatch.setattr(subprocess, "Popen", _cannot_exec)  # as if the file were not there
        got = stitch.probe_sdk(tmp_path / "missing" / "MediaSDKTest.exe")
        assert got["runs"] is False and got["version"] is None
        assert got["error"]


# --------------------------------------------------------------------------- _stitch_one
@pytest.fixture
def clip() -> X3Clip:
    return x3clip(frames=30, duration=1.0)


@pytest.fixture
def paths_(tmp_path: Path):
    out_dir = tmp_path / "stitched"
    out_dir.mkdir()
    out = out_dir / "VID_20260101_100000_001.equirect.mp4"
    part = out.with_name(out.name + ".partial.mp4")
    return out_dir, out, part


_REAL_VERIFY = stitch._verify


@pytest.fixture(autouse=True)
def no_ffprobe(monkeypatch: pytest.MonkeyPatch):
    """Replace the ffprobe-based verification (no ffmpeg needed in tests)."""
    monkeypatch.setattr(stitch, "_verify", lambda clip, path: [])


INVALID = (1, b"", f"x: {x3.FFPROBE_INVALID_DATA}\n".encode())  # ffprobe on a broken file
GOOD = (0, b'{"streams": [{"width": 400, "height": 200, "nb_frames": "30"}]}', b"")


def _no_answer(kind: str):
    """An ffprobe that gave no answer about the file."""
    from cutpoint.errors import FFmpegError  # noqa: PLC0415

    return {
        "timeout": FFmpegError("ffprobe timed out after 120s on x"),
        "missing": FileNotFoundError(2, "No such file or directory", "ffprobe"),
        "denied": (1, b"", b"x: Permission denied\n"),
        "empty": (0, b"", b""),
    }[kind]


def _ffprobe(monkeypatch: pytest.MonkeyPatch, *answers) -> list[object]:
    """The real stitch check, with ffprobe's process (``ffmpeg_utils._exec``) giving
    ``answers`` in turn: ``(exit, stdout, stderr)`` or an exception to raise. The second
    probe does not wait. Returns the answers not used."""
    from cutpoint import ffmpeg_utils  # noqa: PLC0415

    left = list(answers)

    def exec_(tool, args, timeout, path):
        a = left.pop(0)
        if isinstance(a, BaseException):
            raise a
        return subprocess.CompletedProcess(args, *a)

    monkeypatch.setattr(stitch, "_verify", _REAL_VERIFY)
    monkeypatch.setattr(stitch, "REPROBE_DELAY_S", 0.0)
    monkeypatch.setattr(ffmpeg_utils, "_exec", exec_)
    return left


def _log(out_dir: Path) -> str:
    logs = list((out_dir / "logs").glob("*.log"))
    assert len(logs) == 1, logs
    return logs[0].read_text(encoding="utf-8")


class TestStitchOne:
    @pytest.mark.slow
    def test_success(self, fake, clip, paths_):
        out_dir, out, part = paths_
        cmd = fake("ok", part, "-enable_flowstate", "-enable_stitchfusion")
        rec = stitch._stitch_one(clip, cmd, part, out, out_dir, None)
        assert rec["status"] == "ok"
        assert out.is_file() and not part.exists()
        assert out.stat().st_size == 1_200_000
        log_file = out_dir / "logs" / "VID_20260101_100000_001.log"
        assert Path(rec["log_file"]) == log_file and log_file.is_file()
        text = _log(out_dir)
        assert "result: ok; verify: ok" in text
        assert "===== stdout =====" in text and "===== stderr =====" in text
        assert "synthetic log" in text and "synthetic stderr line" in text
        assert "日本" in text  # UTF-8 preserved in the log
        assert rec["sdk"]["progress"] == 100 and rec["sdk"]["errors"] == []

    @pytest.mark.slow
    def test_success_writes_sidecar(self, fake, clip, paths_):
        out_dir, out, part = paths_
        cmd = fake("ok", part, "-stitch_type", "optflow", "-enable_stitchfusion")
        stitch._stitch_one(clip, cmd, part, out, out_dir, None)
        side = out_dir / "VID_20260101_100000_001.equirect.json"
        assert project.equirect_sidecar(out) == side
        meta = json.loads(side.read_text(encoding="utf-8"))
        assert meta == {
            "version": project.EQUIRECT_META_VERSION,
            "stitch_args": ["-stitch_type", "optflow", "-enable_stitchfusion"],
            "sdk_version": None,  # the fake's path has no MediaSDK-<version> folder
        }
        assert project.equirect_flowstate(out) is False

    @pytest.mark.slow
    def test_verification_notes_are_a_warning_not_the_status(
        self, fake, clip, paths_, monkeypatch, caplog
    ):
        """A209: the status stays ``ok``; the notes are ``verify`` and a WARNING."""
        out_dir, out, part = paths_
        monkeypatch.setattr(stitch, "_verify", lambda c, p: ["not 2:1 (10x10)"])
        rec = stitch._stitch_one(clip, fake("ok", part), part, out, out_dir, None)
        assert rec["status"] == "ok" and rec["verify"] == "not 2:1 (10x10)"
        assert out.is_file()
        assert "failed its check: not 2:1 (10x10)" in caplog.text
        assert "result: ok; verify: not 2:1 (10x10)" in _log(out_dir)

    @pytest.mark.slow
    def test_an_unreadable_stitch_is_a_failure_and_removed(self, fake, clip, paths_, monkeypatch):
        """An unreadable stitch was kept as ok and its render failed: it is a failed stitch,
        its partial removed, so the export uses the 360 preview."""
        out_dir, out, part = paths_
        left = _ffprobe(monkeypatch, INVALID, INVALID)  # the same answer twice
        rec = stitch._stitch_one(clip, fake("ok", part), part, out, out_dir, None)
        assert left == []
        assert rec["status"] == "failed"
        assert "the stitched file is unreadable (no video size)" in rec["error"]
        assert not out.exists() and not part.exists()
        assert not project.equirect_sidecar(out).exists()
        assert "result: FAILED:" in _log(out_dir)

    @pytest.mark.slow
    @pytest.mark.parametrize("kind", ["timeout", "missing", "denied", "empty"])
    def test_a_probe_that_could_not_run_keeps_the_stitch(
        self, fake, clip, paths_, monkeypatch, kind
    ):
        """A probe that could not run must not delete a good stitch."""
        out_dir, out, part = paths_
        _ffprobe(monkeypatch, _no_answer(kind))
        rec = stitch._stitch_one(clip, fake("ok", part), part, out, out_dir, None)
        assert rec["status"] == "ok" and rec["verify"] == stitch.NOT_CHECKED
        assert out.stat().st_size == 1_200_000 and not part.exists()
        assert project.equirect_sidecar(out).is_file()

    @pytest.mark.slow
    @pytest.mark.parametrize(
        ("second", "verify"),
        [(GOOD, None), (_no_answer("timeout"), stitch.NOT_CHECKED)],
        ids=["reads it", "no answer"],
    )
    def test_a_passing_invalid_data_answer_keeps_the_stitch(
        self, fake, clip, paths_, monkeypatch, second, verify
    ):
        """One "invalid data" answer (a read that failed for a moment) must not delete a good
        stitch: the second probe's answer counts."""
        out_dir, out, part = paths_
        _ffprobe(monkeypatch, INVALID, second)
        rec = stitch._stitch_one(clip, fake("ok", part), part, out, out_dir, None)
        assert rec["status"] == "ok" and rec.get("verify") == verify
        assert out.stat().st_size == 1_200_000 and not part.exists()

    @pytest.mark.slow
    def test_stale_partial_is_replaced(self, fake, clip, paths_):
        out_dir, out, part = paths_
        part.write_bytes(b"stale")
        rec = stitch._stitch_one(clip, fake("ok", part), part, out, out_dir, None)
        assert rec["status"] == "ok" and out.stat().st_size == 1_200_000

    @pytest.mark.slow
    def test_exit_zero_with_error_line_fails_and_removes_partial(self, fake, clip, paths_):
        out_dir, out, part = paths_
        rec = stitch._stitch_one(clip, fake("error", part), part, out, out_dir, None)
        assert rec["status"] == "failed"
        assert "error: synthetic failure é" in rec["error"]
        assert not part.exists() and not out.exists()
        assert "synthetic failure" in rec["log"]
        text = _log(out_dir)
        assert "result: FAILED:" in text and "synthetic failure é" in text
        assert not project.equirect_sidecar(out).exists()

    @pytest.mark.slow
    def test_timeout_fails_with_captured_output_in_log(self, fake, clip, paths_, gated):
        out_dir, out, part = paths_
        rec = stitch._stitch_one(clip, fake("hang", part), part, out, out_dir, 0.01)
        assert rec["status"] == "failed"
        assert rec["error"].startswith("timed out after 0s (pano.stitch_timeout_s)")
        assert "process killed" in rec["error"]
        assert not part.exists() and not out.exists()
        text = _log(out_dir)
        assert "TIMED OUT" in text
        assert "SYNTHETIC-CAPTURED-LINE é" in text

    @pytest.mark.slow
    def test_interrupt_removes_partial_logs_output_and_reraises(
        self, fake, clip, paths_, gated, monkeypatch
    ):
        monkeypatch.setattr(procs, "SOFT_STOP_S", 0.2)
        out_dir, out, part = paths_
        gated.interrupt = True
        with pytest.raises(stitch.SdkInterrupted):
            stitch._stitch_one(clip, fake("hang", part), part, out, out_dir, None)
        assert not part.exists() and not out.exists()
        text = _log(out_dir)
        assert "interrupted (Ctrl-C); partial output removed" in text
        assert "SYNTHETIC-CAPTURED-LINE é" in text

    def test_plain_keyboard_interrupt_still_cleans_up(self, clip, paths_, monkeypatch):
        out_dir, out, part = paths_
        part.write_bytes(b"x")

        def boom(*a, **k):
            raise KeyboardInterrupt

        monkeypatch.setattr(stitch, "run_sdk", boom)
        with pytest.raises(KeyboardInterrupt):
            stitch._stitch_one(clip, ["sdk"], part, out, out_dir, None)
        assert not part.exists()
        assert "interrupted" in _log(out_dir)

    def test_cannot_start_returns_failed_record(self, clip, paths_, tmp_path, monkeypatch):
        monkeypatch.setattr(subprocess, "Popen", _cannot_exec)  # as if the file were not there
        out_dir, out, part = paths_
        cmd = [str(tmp_path / "missing-sdk.exe"), "-inputs", "a"]
        rec = stitch._stitch_one(clip, cmd, part, out, out_dir, None)
        assert rec["status"] == "failed" and rec["error"].startswith("could not start:")
        assert "could not start" in _log(out_dir)

    @pytest.mark.slow
    def test_low_bitrate_lowers_the_size_floor(self, fake, clip, paths_):
        out_dir, out, part = paths_
        clip.duration = 100.0  # default floor: 12.5 MB > the fake's 1.2 MB
        rec = stitch._stitch_one(clip, fake("ok", part), part, out, out_dir, None)
        assert rec["status"] == "failed" and "output only" in rec["error"]
        assert not part.exists() and not out.exists()
        rec = stitch._stitch_one(
            clip, fake("ok", part, "-bitrate", "320000"), part, out, out_dir, None
        )
        assert rec["status"] == "ok"

    @pytest.mark.slow
    def test_locked_partial_is_left_with_a_warning(self, fake, clip, paths_, monkeypatch, caplog):
        out_dir, out, part = paths_
        real_unlink = Path.unlink
        calls = []

        def unlink(self, missing_ok=False):
            if self == part:
                calls.append(self)
                if len(calls) > 1:  # the first call is the stale-partial cleanup
                    raise PermissionError(32, "in use by another process")
            return real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", unlink)
        monkeypatch.setattr(stitch, "PARTIAL_RM_DELAY_S", 0.0)
        with caplog.at_level("WARNING", logger="cutpoint.pano.stitch"):
            rec = stitch._stitch_one(clip, fake("error", part), part, out, out_dir, None)
        assert rec["status"] == "failed"  # no exception despite the locked file
        assert len(calls) == 1 + stitch.PARTIAL_RM_ATTEMPTS
        assert any("could not remove partial output" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- misc helpers
class _LockedFile:
    """Stands in for a ``Path`` whose ``unlink`` fails ``fails`` times."""

    def __init__(self, fails: int) -> None:
        self.fails = fails
        self.calls = 0

    def unlink(self, missing_ok: bool = False) -> None:
        self.calls += 1
        if self.calls <= self.fails:
            raise PermissionError(32, "in use by another process")

    def __str__(self) -> str:
        return "locked.partial.mp4"


class TestRemovePartial:
    def test_retries_until_it_succeeds(self, caplog):
        f = _LockedFile(fails=2)
        with caplog.at_level("WARNING", logger="cutpoint.pano.stitch"):
            stitch._remove_partial(f, attempts=5, delay_s=0)  # type: ignore[arg-type]
        assert f.calls == 3
        assert not caplog.records


class TestHelpers:
    @pytest.mark.parametrize(
        "args, rate",
        [
            (["-bitrate", "320000"], 10_000),  # 320 kb/s -> a quarter of 40 kB/s
            (["-bitrate", "100000000"], stitch.MIN_OUTPUT_BYTES_PER_S),  # never raised
            (["-bitrate", "8"], 0),  # the absolute floor holds
        ],
    )
    def test_min_bytes_follows_a_low_bitrate(self, clip, args, rate):
        clip.duration = 1000.0
        assert stitch._min_bytes(clip, args) == max(stitch.MIN_OUTPUT_BYTES, 1000 * rate)

    def test_require_sdk_missing_message(self):
        with pytest.raises(stitch.SdkNotConfigured, match="Media SDK not found"):
            stitch.require_sdk()

    def test_require_sdk_configured_but_absent(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CUTPOINT_INSTA360_SDK", str(tmp_path / "nope.exe"))
        with pytest.raises(stitch.SdkNotConfigured, match="does not exist"):
            stitch.require_sdk()

    def test_stitch_command_reads_moved_footage_through_source_remap(
        self, home, tmp_path, monkeypatch
    ):
        old, new = tmp_path / "old", tmp_path / "new"
        names = ["a_00_.insv", "a_10_.insv"]
        for n in names:
            write(new / n)
        remap(home, monkeypatch, old, new)
        clip = x3clip(start_local="t", insv=[str(old / n) for n in names])
        cmd = stitch.stitch_command(tmp_path / "sdk", clip, tmp_path / "o.mp4")
        assert cmd[1:4] == ["-inputs", *(str(new / n) for n in names)]

    def test_stitch_command_validates_extra_args(self, tmp_path):
        clip = x3clip(start_local="t", insv=["a_00_.insv", "a_10_.insv"])
        cmd = stitch.stitch_command(tmp_path / "sdk", clip, tmp_path / "o.mp4", ["-enable_denoise"])
        assert cmd[1:4] == ["-inputs", "a_00_.insv", "a_10_.insv"]
        assert cmd[-1] == "-enable_denoise"
        with pytest.raises(ValueError, match="stitch_type"):
            stitch.stitch_command(tmp_path / "sdk", clip, tmp_path / "o.mp4", ["-stitch_type", "x"])


# --------------------------------------------------------------------------- args (project.py)
def _config(**pano) -> None:
    set_config(paths.home(), pano=pano)


class TestValidateStitchArgs:
    def test_rejected_types(self):
        with pytest.raises(ValueError, match="Unsupported -stitch_type"):
            project.validate_stitch_args(["-stitch_type", "template"])

    @pytest.mark.parametrize("size", ["5760x2000", "big"])
    def test_bad_output_sizes(self, size):
        with pytest.raises(ValueError, match="Invalid -output_size"):
            project.validate_stitch_args(["-output_size", size])


@pytest.mark.parametrize("flag", ["-output", "-inputs"])
def test_stitch_args_never_set_the_output_or_inputs(flag):
    """A661: a second -output would make the SDK write where cutpoint does not check."""
    with pytest.raises(ValueError, match=f"{flag} is set by cutpoint"):
        project.validate_stitch_args([flag, "elsewhere.mp4"])


def test_a_stitch_holds_the_lock_of_its_output(tmp_path, monkeypatch):
    """A660: two runs (projects share the stitched folder) never stitch one output at once."""
    from cutpoint import folders  # noqa: PLC0415
    from cutpoint.errors import FolderBusyError  # noqa: PLC0415

    out_dir = tmp_path / "stitched"
    out_dir.mkdir()
    _config(stitched_dir=str(out_dir))
    clip = x3clip(clip_id="001", start_local="t", insv=["VID_20260101_100000_00_001.insv"])
    monkeypatch.setattr(stitch, "require_sdk", lambda: tmp_path / "sdk")
    monkeypatch.setattr(stitch, "_need_gb", lambda c: 0.0)
    monkeypatch.setattr(stitch, "MIN_FREE_GB", 0.0)
    ran: list[object] = []
    monkeypatch.setattr(stitch, "_stitch_one", lambda *a, **_kw: ran.append(a) or {"status": "ok"})
    with folders.swap_lock(project.sdk_output(clip)), pytest.raises(FolderBusyError):
        stitch.stitch_clips([clip])
    assert ran == []
    assert stitch.stitch_clips([clip]) == [{"status": "ok"}]


NO_PANO = object()  # no pano section in config.json
DEFAULT_ARGS = list(project.DEFAULT_STITCH_ARGS)
AISTITCH = ["-stitch_type", "aistitch", "-output_size", "2880x1440"]
WITH_NONE = ["-stitch_type", "optflow", None]


@pytest.mark.parametrize(
    ("read", "pano", "expected"),
    [
        # pano.stitch_args: a list of strings (numbers stringified), checked by the validator
        ("stitch_args", NO_PANO, DEFAULT_ARGS),
        ("stitch_args", {"stitch_args": AISTITCH}, AISTITCH),
        ("stitch_args", {"stitch_args": ["-bitrate", 100000000]}, ["-bitrate", "100000000"]),
        ("stitch_args", {"stitch_args": ["-stitch_type", "template"]}, "template"),
        ("stitch_args", {"stitch_args": "-stitch_type optflow"}, "must be a list"),
        ("stitch_args", {"stitch_args": WITH_NONE}, "items must be strings"),
        # pano.stitch_timeout_s: a positive number of seconds; unset or null is no limit
        ("stitch_timeout_s", {"stitch_timeout_s": 7200}, 7200.0),
        ("stitch_timeout_s", NO_PANO, None),
        ("stitch_timeout_s", {"stitch_timeout_s": None}, None),
        ("stitch_timeout_s", {"stitch_timeout_s": 0}, "stitch_timeout_s"),
        ("stitch_timeout_s", {"stitch_timeout_s": "60"}, "stitch_timeout_s"),
        # pano.auto_stitch: true or false, on by default (also in a section without the key)
        ("auto_stitch", NO_PANO, True),
        ("auto_stitch", {"stitched_dir": "x"}, True),
        ("auto_stitch", {"auto_stitch": False}, False),
        ("auto_stitch", {"auto_stitch": "false"}, "auto_stitch"),
        ("auto_stitch", {"auto_stitch": None}, "auto_stitch"),  # null is not off
        # A214: the renderer's numbers, validated with the key in the message
        ("level_settings", NO_PANO, (0.7, 0.5, project.MAX_FOLLOW_DEG)),
        ("level_settings", {"level_strength": 1, "tilt_follow_s": 0}, (1.0, 0.0, 30.0)),
        ("level_settings", {"level_strength": 5}, "level_strength' must be a number from 0"),
        ("level_settings", {"level_strength": "x"}, "level_strength"),
        ("level_settings", {"tilt_follow_s": None}, "tilt_follow_s"),
        ("level_settings", {"max_follow_deg": True}, "max_follow_deg"),
        ("cmd_every", NO_PANO, 1),
        ("cmd_every", {"cmd_every": 2}, 2),
        ("cmd_every", {"cmd_every": -1}, "cmd_every' must be a whole number"),
        ("cmd_every", {"cmd_every": 1.5}, "cmd_every"),
        ("imu_offset_s", {"imu_offset_s": -0.25}, -0.25),
        ("imu_offset_s", {"imu_offset_s": None}, "imu_offset_s"),
        ("equirect_yaw_offset", {"equirect_yaw_offset": "90"}, "equirect_yaw_offset"),
    ],
)
def test_pano_stitch_settings(read: str, pano: object, expected: object) -> None:
    """The stitch settings of config.json's pano section; a str ``expected`` is the error."""
    if pano is not NO_PANO:
        _config(**pano)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            getattr(project, read)()
        return
    got = getattr(project, read)()
    assert got == expected and type(got) is type(expected)
    if read == "stitch_args" and pano is NO_PANO:
        assert project.FLOWSTATE_ARG not in got


@pytest.mark.parametrize(
    ("pano", "read"),
    [
        ({"studio_dirs": "D:/Studio"}, lambda: project._studio_dirs(x3clip(), [])),
        ({"studio_dirs": ["D:/Studio", 1]}, lambda: project._studio_dirs(x3clip(), [])),
        ({"sdk_exe": 5}, project.sdk_location),
        ({"stitched_dir": ["D:/out"]}, project.stitched_dir),
    ],
)
def test_pano_path_settings_of_the_wrong_type_are_one_error(pano, read, monkeypatch):
    """#1511: a ``pano`` folder or path that is no string is a ValueError naming the key
    (one ERROR line), not ignored or a TypeError."""
    monkeypatch.delenv("CUTPOINT_INSTA360_SDK", raising=False)
    _config(**pano)
    with pytest.raises(ValueError, match=f"'pano.{next(iter(pano))}' must be a"):
        read()


class TestSpaceEstimate:
    def test_estimate_follows_the_configured_bitrate(self, clip):
        """A218: the estimate uses pano.stitch_args' -bitrate (default 100 Mb/s)."""
        clip.duration = 3600.0
        assert stitch._need_gb(clip) == pytest.approx(45 * 1.2)
        _config(stitch_args=["-bitrate", "50000000"])
        assert stitch._need_gb(clip) == pytest.approx(22.5 * 1.2)
        _config(stitch_args=["-stitch_type", "template"])  # invalid: the stitch says so
        assert stitch._need_gb(clip) == pytest.approx(45 * 1.2)

    def test_estimate_adds_up_the_clips(self, clip):
        clip.duration = 3600.0
        assert stitch.estimate_gb([clip, clip]) == pytest.approx(2 * stitch._need_gb(clip))
        assert stitch.estimate_gb([]) == 0

    def test_free_space_of_a_folder_not_made_yet(self, tmp_path, monkeypatch):
        seen = []
        monkeypatch.setattr(
            "shutil.disk_usage", lambda p: seen.append(Path(p)) or SimpleNamespace(free=5e9)
        )
        assert stitch.free_gb(tmp_path / "a" / "b") == pytest.approx(5.0)
        assert seen == [tmp_path]  # its nearest existing parent

    def test_a_short_folder_refuses_with_sizes_and_the_margin(self, tmp_path, monkeypatch):
        out_dir = tmp_path / "stitched"
        _config(stitched_dir=str(out_dir))
        monkeypatch.setattr(stitch, "require_sdk", lambda: Path("sdk.exe"))
        monkeypatch.setattr(
            "shutil.disk_usage", lambda p: SimpleNamespace(free=5e9, total=1e12, used=0)
        )
        small = x3clip(duration=40.0)  # about 600 MB
        with pytest.raises(ValueError) as err:
            stitch.stitch_clips([small])
        assert str(err.value) == (
            f"{out_dir}: 5.0 GB free, clip 001 needs about 600 MB plus 20 GB to spare"
        )

    def test_free_space_unknown(self, tmp_path, monkeypatch):
        def fail(_p):
            raise OSError("offline")

        monkeypatch.setattr("shutil.disk_usage", fail)
        assert stitch.free_gb(tmp_path) is None


# --------------------------------------------------------------------------- SDK discovery
def _fake_exe(root: Path, folder: str, name: str | None = None) -> Path:
    p = root / folder / "bin" / (name or project.SDK_EXE_NAME)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")
    return p


class TestFindSdk:
    def test_newest_version_wins_numerically(self, tmp_path):
        _fake_exe(tmp_path, "MediaSDK-3.1.5-win")
        _fake_exe(tmp_path, "MediaSDK-3.2.0-win")
        newest = _fake_exe(tmp_path, "MediaSDK-3.10.1-win")
        _fake_exe(tmp_path, "MediaSDK-2.99.9-win")
        assert project.find_sdk([tmp_path]) == newest

    def test_versioned_beats_unversioned(self, tmp_path):
        _fake_exe(tmp_path, "unversioned")
        versioned = _fake_exe(tmp_path, "MediaSDK-0.0.1")
        assert project.find_sdk([tmp_path]) == versioned

    def test_searches_every_root_and_any_depth(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        _fake_exe(a / "x" / "y", "MediaSDK-1.0.0")
        newest = _fake_exe(b, "MediaSDK-2.0.0")
        assert project.find_sdk([a, b]) == newest

    def test_missing_or_empty_roots(self, tmp_path):
        assert project.find_sdk([tmp_path / "nope"]) is None
        assert project.find_sdk([]) is None
        assert project.find_sdk([tmp_path]) is None

    def test_default_root_is_under_cutpoint_home(self, home):
        assert project.find_sdk() is None
        want = _fake_exe(home / "sdk" / "insta360", "MediaSDK-3.1.5-win")
        assert project.find_sdk() == want


class TestSdkVersion:
    @pytest.mark.parametrize(
        "path, version",
        [
            ("C:/x/MediaSDK-3.1.5-win/bin/MediaSDKTest.exe", "3.1.5"),
            ("/opt/sdk/bin/MediaSDKTest", None),
            ("/opt/MediaSDK-beta/bin/MediaSDKTest", None),
        ],
    )
    def test_from_folder_name(self, path, version):
        assert project.sdk_version(path) == version


class TestSdkLocation:
    def test_config_beats_auto(self, home, tmp_path):
        _fake_exe(home / "sdk" / "insta360", "MediaSDK-3.1.5")
        cfg_exe = tmp_path / "cfg" / "sdk.exe"  # a configured path need not exist
        _config(sdk_exe=str(cfg_exe))
        assert project.sdk_location() == (cfg_exe, "config")

    def test_env_beats_config_and_auto(self, home, tmp_path, monkeypatch):
        _fake_exe(home / "sdk" / "insta360", "MediaSDK-3.1.5")
        _config(sdk_exe=str(tmp_path / "cfg.exe"))
        monkeypatch.setenv("CUTPOINT_INSTA360_SDK", str(tmp_path / "env.exe"))
        assert project.sdk_location() == (tmp_path / "env.exe", "env")
        assert project.sdk_exe() == tmp_path / "env.exe"


# --------------------------------------------------------------------------- sdk_status / cli
def _probe_result(**kw):
    def probe(exe, timeout_s=stitch.HELP_TIMEOUT_S):
        probe.calls.append(exe)
        return {"runs": True, "version": None, "seconds": 2.0, "error": None, **kw}

    probe.calls = []  # type: ignore[attr-defined]
    return probe


class TestSdkStatus:
    def test_origin_none(self, monkeypatch):
        monkeypatch.setattr(stitch, "probe_sdk", lambda *a, **k: pytest.fail("probed"))
        status = stitch.sdk_status()
        assert (status["origin"], status["exe"], status["found"]) == ("none", None, False)

    def test_configured_but_missing(self, tmp_path, monkeypatch):
        missing = tmp_path / "nope" / project.SDK_EXE_NAME
        _config(sdk_exe=str(missing))
        monkeypatch.setattr(stitch, "probe_sdk", lambda *a, **k: pytest.fail("probed"))
        status = stitch.sdk_status()
        assert (status["origin"], status["exe"]) == ("config", str(missing))
        assert status["found"] is False and status["runs"] is False

    def test_auto_detected_folder_version_wins(self, home, monkeypatch):
        exe = _fake_exe(home / "sdk" / "insta360", "MediaSDK-3.1.5")
        probe = _probe_result(version="9.9.9", seconds=1.25)
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        status = stitch.sdk_status()
        assert (status["origin"], status["exe"]) == ("auto", str(exe))
        assert status["found"] is True and status["runs"] is True
        assert status["version"] == "3.1.5" and status["help_seconds"] == 1.25
        assert probe.calls == [exe]

    def test_auto_detected_version_from_probe(self, home, monkeypatch):
        _fake_exe(home / "sdk" / "insta360", "plain")
        monkeypatch.setattr(stitch, "probe_sdk", _probe_result(version="9.9.9"))
        assert stitch.sdk_status()["version"] == "9.9.9"

    def test_auto_detected_but_does_not_run(self, home, monkeypatch):
        _fake_exe(home / "sdk" / "insta360", "plain")
        monkeypatch.setattr(stitch, "probe_sdk", _probe_result(runs=False, error="boom"))
        s = stitch.sdk_status()
        assert s["found"] is True and s["runs"] is False
        assert s["version"] is None and s["error"] == "boom"


class TestSdkProbeCache:
    @pytest.fixture
    def exe(self, home):
        return _fake_exe(home / "sdk" / "insta360", "plain")

    def test_a_success_is_cached_for_the_day(self, exe, monkeypatch):
        probe = _probe_result(version="9.9.9")
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        first = stitch.sdk_status()
        monkeypatch.setattr(stitch, "probe_sdk", lambda *a, **k: pytest.fail("probed again"))
        second = stitch.sdk_status()
        assert len(probe.calls) == 1
        assert second["runs"] is True and second["version"] == "9.9.9"
        assert second["help_seconds"] == first["help_seconds"] and second["timed_out"] is False

    def test_the_file_sits_in_the_home_cache_folder(self, exe, home, monkeypatch):
        monkeypatch.setattr(stitch, "probe_sdk", _probe_result())
        stitch.sdk_status()
        assert (paths.cache_dir() / stitch.PROBE_CACHE_NAME).is_file()
        assert paths.cache_dir().is_relative_to(home)

    def test_a_changed_mtime_probes_again(self, exe, monkeypatch):
        probe = _probe_result()
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        stitch.sdk_status()
        st = exe.stat()
        os.utime(exe, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        stitch.sdk_status()
        assert len(probe.calls) == 2

    def test_a_changed_path_probes_again(self, exe, home, monkeypatch):
        probe = _probe_result()
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        stitch.sdk_status()
        _config(sdk_exe=str(_fake_exe(home / "other", "plain")))
        stitch.sdk_status()
        assert len(probe.calls) == 2

    def test_another_day_probes_again(self, exe, monkeypatch):
        probe = _probe_result()
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        stitch.sdk_status()
        key = stitch._probe_key
        monkeypatch.setattr(stitch, "_probe_key", lambda e: {**key(e), "day": "2000-01-01"})
        stitch.sdk_status()
        assert len(probe.calls) == 2

    def test_a_failure_is_not_cached(self, exe, monkeypatch):
        probe = _probe_result(runs=False, error="boom")
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        stitch.sdk_status()
        stitch.sdk_status()
        assert len(probe.calls) == 2
        assert not (paths.cache_dir() / stitch.PROBE_CACHE_NAME).exists()

    def test_a_timeout_is_not_cached_and_says_so(self, exe, monkeypatch):
        probe = _probe_result(runs=False, error="timed out after 60", timed_out=True)
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        s = stitch.sdk_status()
        assert s["runs"] is False and s["timed_out"] is True
        stitch.sdk_status()
        assert len(probe.calls) == 2
        assert not (paths.cache_dir() / stitch.PROBE_CACHE_NAME).exists()
        plan = stitch.plan_stitch(exe.parent, list)
        [(level, message)] = plan.notes
        assert level == "WARNING" and "probe timed out (the GPU may be busy)" in message
        assert "does not run" not in message

    def test_a_failure_after_a_success_keeps_nothing_stale(self, exe, monkeypatch):
        monkeypatch.setattr(stitch, "probe_sdk", _probe_result())
        stitch.sdk_status()
        st = exe.stat()
        os.utime(exe, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        monkeypatch.setattr(stitch, "probe_sdk", _probe_result(runs=False, error="boom"))
        assert stitch.sdk_status()["runs"] is False  # the stale entry is ignored

    @pytest.mark.parametrize("text", ["{not json", "[1, 2]", '{"exe": 1}', ""])
    def test_a_corrupt_cache_file_is_ignored(self, exe, monkeypatch, text):
        probe = _probe_result()
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        stitch.sdk_status()
        file = paths.cache_dir() / stitch.PROBE_CACHE_NAME
        file.write_text(text, "utf-8")
        assert stitch.sdk_status()["runs"] is True
        assert len(probe.calls) == 2
        assert json.loads(file.read_text("utf-8"))["exe"]  # overwritten by the success

    def test_a_bad_seconds_value_is_ignored(self, exe, monkeypatch):
        probe = _probe_result()
        monkeypatch.setattr(stitch, "probe_sdk", probe)
        stitch.sdk_status()
        file = paths.cache_dir() / stitch.PROBE_CACHE_NAME
        file.write_text(
            json.dumps({**json.loads(file.read_text("utf-8")), "seconds": "x"}), "utf-8"
        )
        stitch.sdk_status()
        assert len(probe.calls) == 2


class TestCliStatus:
    def _sdk_lines(self, caplog) -> list[str]:
        with caplog.at_level(logging.INFO, logger="cutpoint"):
            pano_cli.cmd_status(argparse.Namespace(project=None))
        return [r.getMessage() for r in caplog.records if r.getMessage().startswith("SDK:")]

    def test_without_project_logs_the_sdk_line_only(self, home, monkeypatch, caplog):
        exe = _fake_exe(home / "sdk" / "insta360", "MediaSDK-3.1.5")
        monkeypatch.setattr(stitch, "probe_sdk", _probe_result())
        (line,) = self._sdk_lines(caplog)
        assert line.startswith(f"SDK: {exe}")
        assert "(auto-detected)" in line and "version 3.1.5" in line and ", runs" in line
        assert len(caplog.records) == 1

    def test_a_timeout_line_says_timed_out(self, home, monkeypatch, caplog):
        _fake_exe(home / "sdk" / "insta360", "MediaSDK-3.1.5")
        monkeypatch.setattr(
            stitch, "probe_sdk", _probe_result(runs=False, error="timed out", timed_out=True)
        )
        (line,) = self._sdk_lines(caplog)
        assert "probe TIMED OUT (the GPU may be busy)" in line and "does NOT run" not in line

    def test_not_found(self, caplog):
        lines = self._sdk_lines(caplog)
        assert len(lines) == 1 and lines[0].startswith("SDK: not found")


class TestCliStitchFromClips:
    @pytest.fixture
    def proj(self, monkeypatch):
        from cutpoint.config import projects_dir  # noqa: PLC0415

        proj = projects_dir() / "trip-360"
        man = proj / "clips_review" / "manifest.json"
        man.parent.mkdir(parents=True)
        man.write_text(json.dumps({"clips": [{"source": "D:/cam/VID_001.insv"}]}), "utf-8")
        clips = {
            n: SimpleNamespace(clip_id=n, source=f"D:/cam/VID_{n}.insv", insv=[])
            for n in ("001", "002")
        }
        monkeypatch.setattr(project, "load", lambda _p: clips)
        self.stitched: list[list[str]] = []
        monkeypatch.setattr(
            stitch,
            "stitch_clips",
            lambda clips, **_kw: self.stitched.append([c.clip_id for c in clips]) or [],
        )
        return proj

    def _run(self, from_clips: str | None, segments: str | None = None) -> None:
        pano_cli.cmd_stitch(
            argparse.Namespace(
                project="trip-360",
                clips=None,
                from_clips=from_clips,
                segments=segments,
                top=None,
                max_total=None,
                force=False,
                dry_run=True,
            )
        )

    @pytest.mark.parametrize(
        "arg",
        [
            "projects/trip-360/clips_review",
            "clips_review",
            "ABSOLUTE",
            pytest.param(
                r"projects\trip-360\clips_review",
                marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows separators"),
            ),
        ],
    )
    def test_folder_forms_resolve(self, proj, arg):
        self._run(str(proj / "clips_review") if arg == "ABSOLUTE" else arg)
        assert self.stitched == [["001"]]

    def test_segments_select_only_their_sources(self, proj):
        (proj / "VID_001.insv").write_bytes(b"x")
        seg = {"source": "VID_001.insv", "start": 1, "end": 5, "category": "run"}
        (proj / "mix_segments.json").write_text(json.dumps([seg, seg]), "utf-8")
        self._run(None, segments="mix_segments.json")  # relative = inside the project
        assert self.stitched == [["001"]]

    def test_missing_folder_is_a_clear_error(self, proj):
        with pytest.raises(FileNotFoundError, match=r"clips folder not found: .*nope"):
            self._run("projects/trip-360/nope")
        assert self.stitched == []


# --------------------------------------------------------------------------- sidecar
class TestSidecar:
    def test_write_records_args_after_output_and_sdk_version(self, tmp_path):
        exe = tmp_path / "MediaSDK-3.1.5-20260101-win64" / "bin" / "MediaSDKTest.exe"
        out = tmp_path / "VID_x_001.equirect.mp4"
        cmd = [str(exe), "-inputs", "a.insv", "b.insv", "-output", str(out), "-enable_flowstate"]
        side = stitch.write_sidecar(out, cmd)
        assert side == tmp_path / "VID_x_001.equirect.json"
        meta = json.loads(side.read_text(encoding="utf-8"))
        assert meta == {
            "version": project.EQUIRECT_META_VERSION,
            "stitch_args": ["-enable_flowstate"],
            "sdk_version": "3.1.5",
        }
        assert project.equirect_flowstate(out) is True

    def test_write_error_removes_stale_sidecar(self, tmp_path, monkeypatch, caplog):
        out = tmp_path / "VID_x_001.equirect.mp4"
        side = project.equirect_sidecar(out)
        side.write_text(json.dumps({"stitch_args": []}), encoding="utf-8")

        def fail(*_a, **_k):
            raise PermissionError("locked")

        monkeypatch.setattr(stitch.cache, "save_json", fail)
        with caplog.at_level(logging.WARNING):
            stitch.write_sidecar(out, ["sdk", "-output", str(out), "-enable_stitchfusion"])
        assert not side.exists()
        assert "could not write" in caplog.text
        assert project.equirect_flowstate(out) is None


class TestSidecarOnRestitch:
    @pytest.mark.slow
    def test_force_removes_old_sidecar_before_replacing(self, fake, clip, paths_, monkeypatch):
        """An interruption between the rename and the new sidecar leaves no stale record."""
        out_dir, out, part = paths_
        out.write_bytes(b"old")
        old = {"version": 1, "stitch_args": ["-enable_stitchfusion"]}
        project.equirect_sidecar(out).write_text(json.dumps(old), encoding="utf-8")
        monkeypatch.setattr(stitch, "write_sidecar", lambda o, c: None)  # "interrupted"
        rec = stitch._stitch_one(clip, fake("ok", part), part, out, out_dir, None)
        assert rec["status"] == "ok" and out.stat().st_size == 1_200_000
        assert not project.equirect_sidecar(out).exists()
        assert project.equirect_flowstate(out) is None

    def test_existing_without_clean_sidecar_warns(self, tmp_path, caplog):
        out_dir = tmp_path / "stitched"
        out_dir.mkdir()
        _config(stitched_dir=str(out_dir))
        clips = [
            x3clip(clip_id=n, start_local="t", insv=[f"VID_20260101_100000_00_{n}.insv"])
            for n in ("001", "002", "003")
        ]
        sidecars = {"001": None, "002": ["-enable_flowstate"], "003": ["-enable_stitchfusion"]}
        for c in clips:
            out = project.sdk_output(c)
            out.write_bytes(b"x")
            args = sidecars[c.clip_id]
            if args is not None:
                meta = json.dumps({"version": 1, "stitch_args": args})
                project.equirect_sidecar(out).write_text(meta, encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            recs = stitch.stitch_clips(clips, dry_run=True)
        assert [r["status"] for r in recs] == ["exists"] * 3
        warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warned) == 2
        assert "clip 001" in warned[0] and "no sidecar" in warned[0]
        assert "--clips 001 --force" in warned[0]
        assert "clip 002" in warned[1] and "FlowState" in warned[1]
        assert "--clips 002 --force" in warned[1]


@pytest.mark.parametrize(
    ("stream", "frames", "want"),
    [
        ({"width": 400, "height": 200, "nb_frames": "30"}, 30, []),
        ({}, 30, ["unreadable"]),  # ffprobe read it, no video: 0x0 passed the 2:1 test
        ({"width": 0, "height": 0, "nb_frames": "30"}, 30, ["unreadable"]),
        ({"width": 400, "height": 300, "nb_frames": "30"}, 30, ["not 2:1"]),
    ],
)
def test_stitch_check_fails_an_unreadable_file_and_a_wrong_shape(
    monkeypatch, tmp_path, stream, frames, want
) -> None:
    monkeypatch.setattr(x3, "probe_video_stream_or_none", lambda path: stream)
    monkeypatch.setattr(stitch, "REPROBE_DELAY_S", 0.0)
    clip = SimpleNamespace(frames=frames)
    notes = _REAL_VERIFY(clip, tmp_path / "s.mp4")
    assert [n.split(" (")[0] for n in notes if "frames" not in n] == want
