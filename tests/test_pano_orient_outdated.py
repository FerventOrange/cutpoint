"""An orientation track of an older version (``ORIENT_VERSION`` raised by an update) is not
read: ``360 qa`` computes it before the horizon check, ``360 status`` does not call a view
layer present that the new track may reject (#1916). No models, footage or ffmpeg."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import cutpoint.events.visual as V
import cutpoint.ffmpeg_utils as F
from cutpoint import cache
from cutpoint.events.visual import VisualData
from cutpoint.pano import cli as pano_cli
from cutpoint.pano import geometry as G
from cutpoint.pano import qa
from cutpoint.pano import views as VW
from cutpoint.pano.x3 import X3Clip
from pano_helpers import INSV, LRV, rot, swaying, write_views
from test_pano_qa import Models, make_path


@pytest.fixture
def project(home, tmp_path, monkeypatch) -> tuple[Path, Path]:
    """A project with one 360 clip (its files exist, ``pano.json`` lists it), whose IMU gives
    a swaying track; returns ``(project, the clip's .lrv)``."""
    proj = tmp_path / "proj"
    proj.mkdir()
    folder = tmp_path / "footage"
    folder.mkdir()
    lrv = folder / LRV
    lrv.write_bytes(b"x")
    (folder / INSV[0]).write_bytes(b"x")
    rec = X3Clip("001", "2026-01-01T10:00:00", "5.7k", str(lrv), [str(folder / INSV[0])])
    rec.frames, rec.fps, rec.duration = 360, 30.0, 12.0
    cache.save_json(proj / "pano.json", {"clips": [rec.to_json()]})
    track = swaying(rot(0, [-90.0])[0], sway_deg=8.0)
    monkeypatch.setattr(G, "load_imu", lambda _p: (None, None, None))
    monkeypatch.setattr(G, "fuse", lambda *a, **k: track)
    return proj, lrv


def _stale_track(lrv: Path) -> None:
    """Only the cache file of the older version exists (the new one is not computed yet)."""
    old = G._orient_path(lrv).with_name(f"x3-orient-v{G.ORIENT_VERSION - 1}.npz")
    old.parent.mkdir(parents=True, exist_ok=True)
    np.savez(old, up=np.zeros((10, 3)))
    assert G.load_orientation(lrv) is None


def _stub_models(monkeypatch, n: int = 4) -> None:
    ts = np.arange(n) / 2.0
    frames = np.full((n, 36, 64, 3), 128, np.uint8)
    frames[:, :, ::2] = 0
    det = np.zeros((0, 7), np.float32)
    monkeypatch.setattr(V, "VisualModels", Models)
    monkeypatch.setattr(F, "probe", lambda p: SimpleNamespace(duration=2.0))
    monkeypatch.setattr(qa, "decode", lambda video, fps, size: (ts, frames))
    monkeypatch.setattr(
        V,
        "visual_data_from_frames",
        lambda m, t, f: VisualData(t=t, emb=np.zeros((n, 3, 768), np.float16), det=det),
    )
    monkeypatch.setattr(V, "self_boxes", lambda data, rules=None: np.zeros(len(data.det), bool))
    monkeypatch.setattr(V, "prompt_score", lambda emb, pos, neg, models=None: np.zeros((n, 3)))
    monkeypatch.setattr(V, "frame_scores", lambda data, models=None: {})
    monkeypatch.setattr(V, "beauty_score", lambda sc: np.full(n, 0.4))


def _preview(proj: Path, source: Path) -> Path:
    d = proj / "pano_paths" / "mix"
    d.mkdir(parents=True)
    (d / "001_a.mp4").write_bytes(b"")
    path = {**make_path(t1=30.0), "segment": {"start": 2.0}, "source": str(source)}
    (d / "001_a.json").write_text(json.dumps(path), encoding="utf-8")
    return d


def test_qa_computes_an_outdated_orientation_track_before_the_horizon_check(
    project, monkeypatch
) -> None:
    """After an update raised ORIENT_VERSION, ``360 qa`` skipped the horizon check of clips
    already exported (#1916): the track is computed first."""
    proj, lrv = project
    _stale_track(lrv)
    _stub_models(monkeypatch)
    rep = qa.run_qa(_preview(proj, lrv), json_only=True)
    assert rep["clips"][0]["horizon"] is not None
    assert G.load_orientation(lrv) is not None


def test_qa_names_a_recording_it_cannot_read_and_goes_on(project, monkeypatch, caplog) -> None:
    proj, lrv = project
    _stale_track(lrv)
    _stub_models(monkeypatch)
    d = _preview(proj, lrv)
    lrv.with_name(INSV[0]).unlink()  # the recording is not reachable
    with caplog.at_level("WARNING"):
        rep = qa.run_qa(d, json_only=True)
    assert rep["clips"][0]["horizon"] is None and rep["skipped"] == []
    assert "horizon not checked" in caplog.text and LRV in caplog.text


def test_qa_does_not_read_the_imu_of_a_clip_whose_track_is_cached(project, monkeypatch) -> None:
    proj, lrv = project
    G.orientation(lrv, lrv.with_name(INSV[0]), 30.0, 360)
    _stub_models(monkeypatch)
    monkeypatch.setattr(G, "load_imu", lambda _p: pytest.fail("the IMU was read"))
    qa.run_qa(_preview(proj, lrv), json_only=True)


def _status(proj: Path, monkeypatch, caplog) -> tuple[list[dict[str, Any]], str]:
    out: dict[str, Any] = {}
    monkeypatch.setattr(pano_cli, "_log_sdk_status", dict)
    monkeypatch.setattr(pano_cli.jsonout, "output", lambda k, v: out.update({k: v}))
    with caplog.at_level("INFO", logger="cutpoint"):
        pano_cli.cmd_status(argparse.Namespace(project=str(proj)))
    return out["clips"], caplog.text


def test_status_does_not_call_a_layer_present_whose_track_is_not_computed(
    project, monkeypatch, caplog
) -> None:
    """A view layer next to an outdated track is taken as it is until the new track exists,
    and may then be rejected: ``360 status`` says so without reading the IMU (#1916)."""
    proj, lrv = project
    _stale_track(lrv)
    write_views(lrv, {"source": str(lrv)})
    monkeypatch.setattr(G, "load_imu", lambda _p: pytest.fail("status read the IMU"))
    clips, text = _status(proj, monkeypatch, caplog)
    assert clips[0]["views"] is False
    assert "views:old?" in text


def test_status_calls_a_layer_present_once_its_track_agrees(project, monkeypatch, caplog) -> None:
    proj, lrv = project
    G.orientation(lrv, lrv.with_name(INSV[0]), 30.0, 360)
    write_views(lrv, {"source": str(lrv), "forward_axis": G.load_orientation(lrv).forward_axis})
    clips, _ = _status(proj, monkeypatch, caplog)
    assert clips[0]["views"] is VW.views_current(lrv) is True
