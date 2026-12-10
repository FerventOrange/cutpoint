"""``clips`` and ``assemble <project>`` on a 360 project stitch the moments' recordings first,
as ``cutpoint ui``'s clips job does (#1405): :func:`cutpoint.pano.stitch.plan_stitch` decides,
:func:`~cutpoint.pano.stitch.stitch_for_export` stitches in the command.

The project, its recordings and moments are invented; the SDK, the GPU and the free space are
faked, and the export stops at its plan (``clips._plan_export``), after the stitch.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from conftest import run_json, set_config, warning_codes, write
from cutpoint import capabilities, clips
from cutpoint.errors import FolderBusyError, UserError
from cutpoint.pano import project as pano_project
from cutpoint.pano import stitch as pano_stitch
from cutpoint.pano.x3 import X3Clip
from cutpoint.segments import moment_id
from pano_helpers import INSV, LRV, x3clip

STOP = "stopped at the export plan"
REAL_STITCH = pano_stitch.stitch_clips


class Export:
    """Project ``p``: one 360 recording (``pano.json``) with moment ``h001``, its sequence and a
    segments file. ``stitched`` lists the clip ids of each ``stitch_clips`` call; ``planned``
    says, per export plan, whether the recording had its SDK stitch by then."""

    def __init__(self, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        folder = tmp_path / "footage"
        for name in [*INSV, LRV]:
            write(folder / name, b"")
        lrv = str(folder / LRV)
        self.clip = x3clip(lrv=lrv, insv=[str(folder / n) for n in INSV], duration=60)
        self.p = home / "projects" / "p"
        self.p.mkdir(parents=True)
        pano_project.save(self.p, [self.clip])
        cand = {"id": "h001", "source": lrv, "start": 1.0, "end": 5.0, "score": 80, "label": "a"}
        hl = {"style": "action-cam", "sources": [{"path": lrv, "duration": 60.0}]}
        write(self.p / "highlights.json", json.dumps(hl | {"candidates": [cand]}))
        seg = {"id": moment_id(lrv, 1.0, 5.0), "source": lrv, "start": 1.0, "end": 5.0}
        write(self.p / "ui" / "review.json", json.dumps({"segments": [seg | {"label": "a"}]}))
        self.segments = write(tmp_path / "segments.json", json.dumps([seg]))
        self.stitched: list[list[str]] = []
        self.planned: list[bool] = []
        self.result = "ok"
        self.sdk = {"found": True, "runs": True}
        monkeypatch.setattr(pano_stitch, "sdk_status", lambda: self.sdk)
        monkeypatch.setattr(pano_stitch, "free_gb", lambda _folder: 500.0)
        monkeypatch.setattr(capabilities, "nvidia_present", lambda: True)
        monkeypatch.setattr(pano_stitch, "stitch_clips", self.stitch_clips)
        monkeypatch.setattr(clips, "_plan_export", self.plan)

    def stitch_clips(self, chosen: list[X3Clip], **_kw: Any) -> list[dict[str, Any]]:
        self.stitched.append([c.clip_id for c in chosen])
        out = pano_project.sdk_output(chosen[0])
        if self.result == "ok":
            write(out, b"stitched")
        rec = {"clip": chosen[0].clip_id, "output": str(out), "status": self.result}
        return [rec | ({"log_file": str(out) + ".log"} if self.result == "failed" else {})]

    def plan(self, *_a: Any, **_kw: Any) -> None:
        self.planned.append(pano_project.sdk_output(self.clip).is_file())
        raise UserError(STOP)  # one ERROR line, not a bug (#1498)

    def run(self, capsys: pytest.CaptureFixture, argv: list[str]) -> dict:
        """Run ``argv``; the envelope of a run that reached the export plan."""
        code, doc = run_json(capsys, argv)
        assert code == 1 and doc["error"]["message"] == STOP, doc
        return doc


@pytest.fixture
def export(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Export:
    return Export(home, tmp_path, monkeypatch)


SELECTIONS = [
    ["clips", "p", "--sequence"],
    ["clips", "p", "--segments", "SEGMENTS"],
    ["clips", "p", "--top", "1"],
    ["clips", "p", "--ids", "h001"],
    ["clips", "p", "--max-total", "30"],
    ["assemble", "p", "--sequence"],
    ["assemble", "p", "--segments", "SEGMENTS"],
    ["assemble", "p", "--top", "1"],
]


@pytest.mark.parametrize("argv", SELECTIONS, ids=lambda a: f"{a[0]}-{a[2]}")
def test_a_360_export_stitches_the_recordings_of_its_moments_before_it_exports(
    export: Export, capsys: pytest.CaptureFixture, argv: list[str]
) -> None:
    argv = [str(export.segments) if a == "SEGMENTS" else a for a in argv]
    doc = export.run(capsys, argv)
    assert export.stitched == [["001"]]
    assert export.planned == [True]  # the export reads the stitch (auto: sdk first)
    assert "stitch_skipped" not in warning_codes(doc)


def test_stitched_recordings_are_not_stitched_again(
    export: Export, capsys: pytest.CaptureFixture, caplog: pytest.LogCaptureFixture
) -> None:
    write(pano_project.sdk_output(export.clip), b"stitched")
    caplog.set_level(logging.INFO)
    export.run(capsys, ["clips", "p", "--sequence"])
    assert export.stitched == [] and export.planned == [True]
    assert "the 1 recording(s) of this export are stitched" in caplog.messages


@pytest.mark.parametrize(
    "extra",
    [["--no-stitch"], ["--pano-source", "studio"], ["--pano-source", "dfisheye"]],
    ids=["no-stitch", "studio", "dfisheye"],
)
@pytest.mark.parametrize("command", ["clips", "assemble"])
def test_no_stitch_and_a_studio_or_preview_source_stitch_nothing(
    export: Export,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    extra: list[str],
) -> None:
    monkeypatch.setattr(pano_stitch, "sdk_status", lambda: pytest.fail("asked for the SDK"))
    doc = export.run(capsys, [command, "p", "--sequence", *extra])
    assert export.stitched == [] and export.planned == [False]
    assert not any(c.startswith("stitch") for c in warning_codes(doc))


def test_the_pano_source_sdk_stitches_first(export: Export, capsys: pytest.CaptureFixture) -> None:
    export.run(capsys, ["clips", "p", "--sequence", "--pano-source", "sdk"])
    assert export.stitched == [["001"]]


def test_a_flat_project_never_asks_for_the_sdk(
    export: Export,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    (export.p / "pano.json").unlink()
    monkeypatch.setattr(pano_stitch, "sdk_status", lambda: pytest.fail("asked for the SDK"))
    doc = export.run(capsys, ["clips", "p", "--sequence"])
    assert export.stitched == [] and export.planned == [False]
    assert not any("stitch" in m for m in caplog.messages)
    assert not any(c.startswith("stitch") for c in warning_codes(doc))


@pytest.mark.parametrize(
    ("sdk", "said"),
    [
        ({"found": False, "runs": False}, "the Insta360 SDK was not found"),
        ({"found": True, "runs": False}, "the Insta360 SDK does not run"),
        (
            {"found": True, "runs": False, "timed_out": True},
            "the Insta360 SDK probe timed out (the GPU may be busy)",
        ),
    ],
    ids=["no-sdk", "sdk-does-not-run", "sdk-probe-timed-out"],
)
def test_without_a_working_sdk_the_export_goes_on_from_the_preview_with_a_warning(
    export: Export, capsys: pytest.CaptureFixture, sdk: dict, said: str
) -> None:
    export.sdk = sdk
    doc = export.run(capsys, ["clips", "p", "--segments", str(export.segments)])
    assert export.stitched == [] and export.planned == [False]
    [warning] = [w for w in doc["warnings"] if w["code"] == "stitch_skipped"]
    assert said in warning["message"]
    assert warning["message"].endswith(pano_stitch.PREVIEW_NOTE)


def test_without_an_nvidia_gpu_or_room_the_stitch_is_skipped_with_a_warning(
    export: Export, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(capabilities, "nvidia_present", lambda: False)
    doc = export.run(capsys, ["clips", "p", "--sequence"])
    assert warning_codes(doc).count("stitch_skipped") == 1
    monkeypatch.setattr(capabilities, "nvidia_present", lambda: True)
    monkeypatch.setattr(pano_stitch, "free_gb", lambda _folder: pano_stitch.MIN_FREE_GB + 0.1)
    doc = export.run(capsys, ["clips", "p", "--sequence"])
    [warning] = [w for w in doc["warnings"] if w["code"] == "stitch_skipped"]
    assert warning["message"].startswith("not enough free space")
    assert export.stitched == [] and export.planned == [False, False]


def test_auto_stitch_off_exports_the_preview_with_an_info_line(
    export: Export, home: Path, capsys: pytest.CaptureFixture, caplog: pytest.LogCaptureFixture
) -> None:
    set_config(home, pano={"auto_stitch": False})
    caplog.set_level(logging.INFO)
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 1 and export.stitched == [] and export.planned == [False]
    assert not any(c.startswith("stitch") for c in warning_codes(doc))
    said = [r for r in caplog.records if r.getMessage().startswith("pano.auto_stitch is off")]
    assert [r.levelname for r in said] == ["INFO"]
    assert said[0].getMessage().endswith(pano_stitch.PREVIEW_NOTE)


def test_a_failed_stitch_warns_and_the_export_goes_on_from_the_preview(
    export: Export, capsys: pytest.CaptureFixture
) -> None:
    export.result = "failed"
    doc = export.run(capsys, ["clips", "p", "--sequence"])
    assert export.stitched == [["001"]] and export.planned == [False]
    [warning] = [w for w in doc["warnings"] if w["code"] == "stitch_failed"]
    assert warning["message"].startswith("clip 001: the stitch failed")
    assert warning["files"] == [str(pano_project.sdk_output(export.clip)) + ".log"]


def test_a_failed_sdk_run_logs_no_error_line_in_an_export(
    export: Export,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The real ``stitch_clips``, with an SDK that cannot start: a WARNING, as the run exits 0
    (``360 stitch`` keeps its ERROR line)."""

    def cannot_start(*_a: Any, **_kw: Any) -> None:
        raise OSError("cannot run it")

    monkeypatch.setattr(pano_stitch, "stitch_clips", REAL_STITCH)
    monkeypatch.setattr(pano_stitch, "require_sdk", lambda: tmp_path / "MediaSDKTest")
    monkeypatch.setattr(pano_stitch, "MIN_FREE_GB", -1e9)  # no disk-space check
    monkeypatch.setattr(pano_stitch, "run_sdk", cannot_start)
    doc = export.run(capsys, ["clips", "p", "--sequence"])
    assert export.planned == [False]
    assert "stitch_failed" in warning_codes(doc)
    stitch_records = [r for r in caplog.records if r.name == pano_stitch.logger.name]
    assert any("could not start MediaSDKTest" in r.getMessage() for r in stitch_records)
    assert [r.levelname for r in stitch_records if r.levelno >= logging.ERROR] == []


def test_a_stitch_another_run_holds_warns_and_the_export_goes_on(
    export: Export, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(*_a: Any, **_kw: Any) -> list:
        raise FolderBusyError("another run stitches it")

    monkeypatch.setattr(pano_stitch, "stitch_clips", busy)
    doc = export.run(capsys, ["clips", "p", "--sequence"])
    assert export.planned == [False]
    [warning] = [w for w in doc["warnings"] if w["code"] == "stitch_failed"]
    assert warning["message"].startswith("the stitch failed: another run stitches it")


@pytest.mark.parametrize(
    ("argv", "left"),
    [(["clips", "p", "--sequence"], ["progress.json"]), (["assemble", "p", "--top", "1"], [])],
    ids=["clips", "assemble"],
)
def test_ctrl_c_during_the_stitch_stops_the_run_and_leaves_no_folder(
    export: Export,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    left: list[str],
) -> None:
    """No clips folder and no ``.assemble-tmp-<id>``; ``clips`` keeps its progress.json."""
    before = set(export.p.rglob("*"))

    def interrupt(*_a: Any, **_kw: Any) -> list:
        raise KeyboardInterrupt

    monkeypatch.setattr(pano_stitch, "stitch_clips", interrupt)
    code, doc = run_json(capsys, argv)
    assert code == 130 and doc["error"]["code"] == "interrupted", doc
    assert export.planned == []
    assert sorted(str(f.relative_to(export.p)) for f in set(export.p.rglob("*")) - before) == left


def test_a_stitch_that_cannot_start_warns_and_the_export_goes_on(
    export: Export, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(*_a: Any, **_kw: Any) -> list:
        raise pano_stitch.SdkNotConfigured("no MediaSDKTest")

    monkeypatch.setattr(pano_stitch, "stitch_clips", missing)
    doc = export.run(capsys, ["assemble", "p", "--top", "1"])
    assert export.planned == [False]
    [warning] = [w for w in doc["warnings"] if w["code"] == "stitch_failed"]
    assert warning["message"] == f"the stitch failed: no MediaSDKTest; {pano_stitch.PREVIEW_NOTE}"


def test_clips_turns_the_stitch_on_in_its_export_options(
    export: Export, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exported(project, *, selection, options, out_dir=None, force=False):
        assert options.stitch is True  # what turns the stitch on inside export_clips
        return project / "clips"

    monkeypatch.setattr(clips, "export_clips", exported)
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0 and doc["ok"], doc


def test_no_stitch_is_recorded_so_resume_replays_it(
    export: Export, capsys: pytest.CaptureFixture
) -> None:
    export.run(capsys, ["clips", "p", "--sequence", "--no-stitch"])
    record = json.loads((export.p / "progress.json").read_text(encoding="utf-8"))
    assert "--no-stitch" in record["argv"]


def test_edit_and_library_exports_do_not_stitch() -> None:
    assert clips.ExportOptions().stitch is False


def test_no_stitch_needs_a_project_on_assemble(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    folder = tmp_path / "clips"
    folder.mkdir()
    code, doc = run_json(capsys, ["assemble", str(folder), "--no-stitch"])
    assert code == 1 and doc["error"]["code"] == "bad_args"  # as the other project options
    assert "--no-stitch needs a project" in doc["error"]["message"]


def test_an_insv_source_puts_its_recording_in_missing(export: Export) -> None:
    lens = export.clip.insv[0]
    plan = pano_stitch.plan_stitch(export.p, lambda: [lens])
    assert [c.clip_id for c in plan.missing] == ["001"]


def test_a_small_recording_is_sized_in_mb_not_about_0_gb(export: Export) -> None:
    plan = pano_stitch.plan_stitch(export.p, lambda: [export.clip.source])
    [(level, message)] = plan.notes
    assert level == "INFO" and "about 900 MB in" in message and "(500 GB free)" in message


@pytest.mark.parametrize(
    ("gb", "text"),
    [(0.394, "394 MB"), (0.9996, "1.0 GB"), (2.44, "2.4 GB"), (9.96, "10 GB"), (54.0, "54 GB")],
)
def test_format_gb(gb: float, text: str) -> None:
    assert pano_stitch.format_gb(gb) == text
