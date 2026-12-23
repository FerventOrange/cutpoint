"""Rendered-frame direction QA (``cutpoint 360 qa``): flags, pan metrics, aggregation.

No models, ffmpeg or footage: detections, prompt scores and director paths are
synthetic; :func:`run_qa` runs with its decoder and models monkeypatched.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import cutpoint.errors as E
import cutpoint.events.visual as V
import cutpoint.ffmpeg_utils as F
from cutpoint import written
from cutpoint.config import path_key
from cutpoint.events.visual import VisualData
from cutpoint.pano import geometry as G
from cutpoint.pano import qa
from cutpoint.pano import qa_compare as QC
from pano_helpers import orientation

TH = qa.QAThresholds()


class Models:
    """A ``VisualModels`` stand-in that loads nothing."""

    def close(self) -> None:
        pass


def flags_for(
    boxes: list[tuple[float, float, float, float, float, bool]],
    *,
    target: str = "friend",
    gray_std: float = 0.2,
    occl: float = 0.0,
    low: float = 0.0,
    roll: float | None = None,
    th: qa.QAThresholds = TH,
) -> dict:
    """One frame's record for person boxes ``(score, x1, y1, x2, y2, is_self)``."""
    det = np.array([[0, 1, *b[:5]] for b in boxes], float).reshape(-1, 7)
    is_self = np.array([b[5] for b in boxes], bool)
    return qa.frame_flags(
        det,
        is_self,
        1,
        gray_std=np.array([gray_std]),
        occl_zs=np.array([occl]),
        lowinfo_zs=np.array([low]),
        targets=[target],
        roll=None if roll is None else np.array([roll]),
        th=th,
    )[0]


GOOD = (0.99, 0.40, 0.30, 0.60, 0.95, False)  # well framed friend, h 0.65


# --------------------------------------------------------------------------- per-frame flags
def test_clean_frame_has_no_flags_and_a_subject() -> None:
    r = flags_for([GOOD])
    assert r["flags"] == []
    assert r["subj"] == [0.4, 0.3, 0.6, 0.95]
    assert r["size_ok"] is True
    assert r["safe"] is True


def test_subject_is_largest_kept_person_not_self_or_tiny_or_weak() -> None:
    r = flags_for(
        [
            (0.99, 0.10, 0.40, 0.20, 0.60, False),  # small friend, area 0.02
            (0.99, 0.30, 0.20, 0.70, 0.95, True),  # wearer's own body (self)
            (0.40, 0.50, 0.10, 0.90, 0.90, False),  # low score
            (0.99, 0.80, 0.50, 0.81, 0.53, False),  # h 0.03 < subject_min_h
        ]
    )
    assert r["subj"] == [0.1, 0.4, 0.2, 0.6]
    assert len(r["self"]) == 1


def test_occluded_by_large_self_box() -> None:
    assert "occluded" in flags_for([GOOD, (0.99, 0.0, 0.3, 0.6, 1.0, True)])["flags"]
    # a small self box (ski tips at the bottom) is fine
    assert "occluded" not in flags_for([GOOD, (0.99, 0.4, 0.8, 0.7, 1.0, True)])["flags"]


def test_wearer_coming_in_from_the_bottom_is_allowed() -> None:
    arms = (0.99, 0.0, 0.62, 1.0, 1.0, True)  # area 0.38, bottom only
    middle = (0.99, 0.2, 0.3, 0.8, 0.9, True)  # area 0.36 mid-frame
    assert qa.wearer_allowed(np.array([arms[1:5], middle[1:5]]).T, TH).tolist() == [True, False]
    assert flags_for([GOOD, arms])["flags"] == []
    assert "occluded" in flags_for([GOOD, middle])["flags"]


def test_occluded_by_prompt_score() -> None:
    assert "occluded" in flags_for([GOOD], occl=TH.occl_zs + 0.05)["flags"]
    assert "occluded" not in flags_for([GOOD], occl=TH.occl_zs - 0.05)["flags"]


def test_too_close_by_area_or_full_height_and_wide() -> None:
    assert "too_close" in flags_for([(0.99, 0.1, 0.1, 0.95, 0.95, False)])["flags"]  # area .72
    assert "too_close" in flags_for([(0.99, 0.2, 0.0, 0.88, 0.97, False)])["flags"]  # h .97 w .68
    # a seated friend filling half the frame (area 0.5) is a medium shot, not too close
    assert "too_close" not in flags_for([(0.99, 0.25, 0.08, 0.80, 0.99, False)])["flags"]
    # self boxes count too
    assert "too_close" in flags_for([(0.99, 0.0, 0.0, 0.9, 1.0, True)])["flags"]


def test_edge_cut_left_right_and_top() -> None:
    assert "edge_cut" in flags_for([(0.99, 0.0, 0.2, 0.4, 0.98, False)])["flags"]
    assert "edge_cut" in flags_for([(0.99, 0.6, 0.2, 1.0, 0.98, False)])["flags"]
    # head cut at the top while the body ends above the bottom
    assert "edge_cut" in flags_for([(0.99, 0.4, 0.0, 0.6, 0.6, False)])["flags"]


def test_edge_cut_ignores_feet_tight_full_height_and_small_background() -> None:
    assert "edge_cut" not in flags_for([(0.99, 0.4, 0.3, 0.6, 1.0, False)])["flags"]  # feet
    assert "edge_cut" not in flags_for([(0.99, 0.4, 0.0, 0.6, 0.97, False)])["flags"]  # tight
    small_bg = (0.99, 0.0, 0.0, 0.15, 0.48, False)  # area 0.07 at the left edge
    r = flags_for([(0.99, 0.35, 0.2, 0.65, 0.98, False), small_bg])
    assert "edge_cut" not in r["flags"]
    big_bg = (0.99, 0.0, 0.0, 0.25, 0.6, False)  # area 0.15
    assert "edge_cut" in flags_for([(0.99, 0.35, 0.2, 0.65, 0.98, False), big_bg])["flags"]
    # a tiny far subject touching the edge is background, not a framing error
    assert "edge_cut" not in flags_for([(0.99, 0.95, 0.5, 1.0, 0.65, False)])["flags"]


def test_paths_thresholds_count_a_smaller_person_at_the_side_only_in_the_paths_qa() -> None:
    from cutpoint.pano import qa_paths as QP  # noqa: PLC0415

    side = (0.99, 0.0, 0.0, 0.14, 0.6, False)  # area 0.084: 0.075-0.10
    boxes = [(0.99, 0.35, 0.2, 0.65, 0.98, False), side]
    assert "edge_cut" not in flags_for(boxes)["flags"]  # the rendered QA: unchanged
    assert "edge_cut" in flags_for(boxes, th=QP.paths_thresholds(qa.QAThresholds()))["flags"]
    inside = [(0.99, 0.35, 0.2, 0.65, 0.98, False), (0.99, 0.2, 0.0, 0.34, 0.6, False)]
    assert "edge_cut" not in flags_for(inside, th=QP.paths_thresholds(TH))["flags"]  # not a side


def test_edge_cut_ignores_the_wearer_detected_twice() -> None:
    """040_crash t=0: an untagged box around the wearer's self-tagged box at the left edge."""
    twin = (0.99, 0.001, 0.034, 0.206, 0.984, False)
    assert "edge_cut" not in flags_for([twin, (0.99, 0.0015, 0.519, 0.205, 0.994, True)])["flags"]
    assert "edge_cut" in flags_for([twin])["flags"]


def test_low_info_needs_flat_picture_or_confident_prompt() -> None:
    assert "low_info" in flags_for([], gray_std=0.03, low=0.65)["flags"]
    assert "low_info" not in flags_for([], gray_std=0.2, low=0.65)["flags"]
    assert "low_info" in flags_for([], gray_std=0.2, low=0.85)["flags"]


def test_too_far_only_on_friend_target() -> None:
    far = (0.99, 0.45, 0.4, 0.5, 0.5, False)  # h 0.10
    r = flags_for([far], target="friend")
    assert "too_far" in r["flags"]
    assert r["size_ok"] is False
    assert "too_far" not in flags_for([far], target="view")["flags"]


def test_tilt_and_safe_area() -> None:
    assert "tilt" in flags_for([GOOD], roll=-12.5)["flags"]
    assert "tilt" not in flags_for([GOOD], roll=11.0)["flags"]
    assert flags_for([(0.99, 0.02, 0.3, 0.3, 0.95, False)])["safe"] is False


# --------------------------------------------------------------------------- path metrics
def make_path(
    speed: float = 10.0, t0: float = 0.0, t1: float = 20.0, cut_at: float | None = None
) -> dict:
    keys = []
    for t in np.arange(t0, t1 + 1e-6, 0.5):
        k = {"t": float(t), "yaw": speed * (t - t0), "pitch": 0.0, "fov": 86.0, "target": "friend"}
        if cut_at is not None and abs(t - cut_at) < 1e-6:
            k["cut"] = True
        if cut_at is not None and t >= cut_at:
            k["yaw"] += 120.0
            k["target"] = "view"
        keys.append(k)
    return {"keys": keys, "cuts": [cut_at] if cut_at is not None else [], "segment": {}}


def test_pan_metrics_constant_pan() -> None:
    m = qa.pan_metrics(make_path(speed=10.0), 2.0, 10.0)
    assert m["speed_p95"] == pytest.approx(10.0, abs=0.2)
    assert m["speed_max"] == pytest.approx(10.0, abs=0.2)
    assert m["accel_p95"] < 1.0
    assert m["fov_rate_p95"] == 0.0
    assert m["cuts"] == 0
    assert m["min_shot_s"] == pytest.approx(10.0)


def test_pan_metrics_excludes_cut_crossing_and_measures_shots() -> None:
    m = qa.pan_metrics(make_path(speed=5.0, cut_at=6.0), 2.0, 10.0)
    assert m["cuts"] == 1
    assert m["cut_times"] == [4.0]
    assert m["speed_max"] < 10.0  # the 120 deg jump at the cut is not a pan
    assert m["min_shot_s"] == pytest.approx(4.0)
    assert m["cuts_per_min"] == pytest.approx(6.0)


def test_pan_metrics_judge_an_upright_clip_s_pans_in_the_world(monkeypatch) -> None:
    """#547: the director counters an upright clip's camera heading (display yaw = world
    yaw + heading), so its display yaw turns with the camera; the view the viewer sees holds
    still, and its pans are judged in the world. A mounted clip's stay in the display."""
    n = 900
    turn = 25.0 * np.arange(n) / 30.0  # the camera turns 25 deg/s
    upright = G.Orientation(
        t=np.arange(n) / 30.0,
        up=np.tile([0.0, -1.0, 0.0], (n, 1)),
        heading=turn,
        heading_smooth=turn,
        meta={"fps": 30.0},
    )
    path = make_path(speed=25.0)  # held in the world
    assert qa.pan_metrics(path, 2.0, 10.0)["speed_p95"] == pytest.approx(25.0, abs=0.5)
    assert qa.pan_metrics(path, 2.0, 10.0, orient=upright)["speed_p95"] < 0.5
    mounted = orientation(n)
    mounted.heading = mounted.heading_smooth = turn
    m = qa.pan_metrics(path, 2.0, 10.0, orient=mounted)
    assert m["speed_p95"] == pytest.approx(25.0, abs=0.5)
    # the QA of rendered paths loads the cached track of an upright clip's path only
    monkeypatch.setattr(G, "load_orientation", lambda source: upright)
    assert qa.upright_orientation(path | {"source": "x.lrv"}) is None
    assert qa.upright_orientation(path | {"source": "x.lrv", "forward_axis": "+z"}) is upright


def test_targets_at_nearest_key() -> None:
    path = make_path(cut_at=6.0)
    assert qa.targets_at(path, np.array([1.0, 7.2])) == ["friend", "view"]
    assert qa.targets_at(None, np.array([1.0])) == ["unknown"]


def _rolling(roll_deg: np.ndarray) -> G.Orientation:
    """Sky lens up (camera -> world Rp(-90)), rolled about the travel direction (world z)."""
    h = np.radians(roll_deg) / 2
    m = np.sqrt(0.5)
    # (cos h, 0, 0, sin h) * (m, -m, 0, 0)
    q = np.stack([np.cos(h) * m, -np.cos(h) * m, -np.sin(h) * m, np.sin(h) * m], 1)
    return orientation(len(roll_deg), q=q)


def test_horizon_roll_ignores_shake_and_shows_followed_lean() -> None:
    path = make_path(speed=0.0, t1=30.0)
    times = np.arange(2.0, 28.0, 0.1)
    jolt = np.zeros(900)
    jolt[150] = 8.0  # one-frame roll jolt: stabilised away
    assert np.abs(qa.horizon_roll(_rolling(jolt), path, times)).max() < 0.1
    lean = _rolling(10 * np.sin(2 * np.pi * np.arange(900) / 30.0 / 4))  # slow +-10 deg
    roll = np.abs(qa.horizon_roll(lean, path, times)).max()
    assert 1.0 < roll < 3.2  # 30% of the (smoothed) lean is followed by default


def test_covered_lens_is_dark_and_fails_the_clip() -> None:
    gray = np.full((3, 36, 64), 0.5)
    gray[0, 4:] = 0.03  # a hand over the lens, light at the top edge
    gray[1] = 0.18  # dim, but no near-black picture (dusk, fog)
    assert qa.dark_frames(gray, TH).tolist() == [True, False, False]
    dim = np.full((4, 10, 10), 0.4)
    dim[:, :6] = 0.05  # a dim clip throughout: mean 0.19, 60 % near black, but its normal
    assert not qa.dark_frames(dim, TH).any()
    recs = qa.frame_flags(
        np.zeros((0, 7)),
        np.zeros(0, bool),
        3,
        gray_std=np.full(3, 0.2),
        occl_zs=np.zeros(3),
        lowinfo_zs=np.zeros(3),
        targets=["view"] * 3,
        roll=None,
        th=TH,
        dark=qa.dark_frames(gray, TH),
    )
    assert [r["flags"] for r in recs] == [["dark"], [], []]
    frames = [rec(i / 2, []) for i in range(40)]
    frames[30]["flags"] = ["dark"]
    assert qa.aggregate_clip(frames, 2.0, PAN_OK, None, TH)["fails"] == ["dark 0.5s"]


# --------------------------------------------------------------------------- aggregation
def rec(t: float, flags: list[str], subj: list[float] | None = None, target: str = "friend"):
    if subj is None and "nosubj" not in flags:
        subj = [0.4, 0.3, 0.6, 0.95]
    flags = [f for f in flags if f != "nosubj"]
    return {"t": t, "target": target, "flags": flags, "subj": subj, "size_ok": True, "safe": True}


PAN_OK = {"speed_p95": 20.0, "speed_max": 30.0, "min_shot_s": 5.0}


def test_aggregate_clean_clip_passes() -> None:
    frames = [rec(i / 2, []) for i in range(40)]
    a = qa.aggregate_clip(frames, 2.0, PAN_OK, {"p95": 0.5, "max": 1.0}, TH)
    assert a["pass"] is True
    assert a["score"] == 100.0
    assert a["share"]["subject_present"] == 1.0
    assert a["flags"] == []


def test_aggregate_shares_runs_spans_and_score() -> None:
    frames = [rec(i / 2, []) for i in range(40)]
    for i in (4, 5, 6):
        frames[i]["flags"] = ["occluded"]
    frames[20]["flags"] = ["edge_cut"]
    a = qa.aggregate_clip(frames, 2.0, PAN_OK, None, TH)
    assert a["share"]["occluded"] == pytest.approx(0.075)
    assert a["runs"]["occluded"] == pytest.approx(1.5)
    assert a["runs"]["occl_close"] == pytest.approx(1.5)
    assert a["flags"] == [
        {"what": "occluded", "t0": 2.0, "t1": 3.5},
        {"what": "edge_cut", "t0": 10.0, "t1": 10.5},
    ]
    assert a["score"] == pytest.approx(100 * (1 - 2 * 0.075 - 1.5 * 0.025), abs=0.05)
    assert a["pass"] is False
    assert any("occluded+too_close" in f for f in a["fails"])
    assert any("run 1.5s" in f for f in a["fails"])


@pytest.mark.parametrize(
    ("mutate", "fail"),
    [
        (lambda f, p, h: [f[i]["flags"].append("too_close") for i in (3, 4)], "close run"),
        (lambda f, p, h: [f[i].update(subj=None) for i in range(9)], "subject present"),
        (lambda f, p, h: p.update(speed_max=60.0), "pan"),
        (lambda f, p, h: p.update(min_shot_s=1.5), "shot"),
        (lambda f, p, h: h.update(p95=12.5), "horizon"),
    ],
)
def test_pass_rule(mutate, fail: str) -> None:
    frames = [rec(i / 2, []) for i in range(40)]
    pan, hor = dict(PAN_OK), {"p95": 0.5, "max": 1.0}
    mutate(frames, pan, hor)
    a = qa.aggregate_clip(frames, 2.0, pan, hor, TH)
    assert a["pass"] is False
    assert any(fail in f for f in a["fails"]), a["fails"]


def test_single_short_flags_within_limits_pass() -> None:
    frames = [rec(i / 2, []) for i in range(40)]
    frames[10]["flags"] = ["occluded"]  # 2.5%, run 0.5 s
    frames[20]["flags"] = ["edge_cut"]
    frames[21]["flags"] = ["edge_cut"]  # run 1.0 s (fails only above 1.0)
    a = qa.aggregate_clip(frames, 2.0, PAN_OK, None, TH)
    assert a["pass"] is True, a["fails"]


@pytest.mark.parametrize(("flagged", "ok"), [((9,), True), ((3, 12), False)])
def test_single_flagged_frame_is_not_a_share_failure(flagged, ok: bool) -> None:
    # 19 frames: one flagged frame is 5.3 %, above the 3 % / 5 % shares
    frames = [rec(i / 2, []) for i in range(19)]
    for i in flagged:
        frames[i]["flags"] = ["occluded"]
    a = qa.aggregate_clip(frames, 2.0, PAN_OK, None, TH)
    assert a["pass"] is ok, a["fails"]


VL = {"model": "m", "frames": 4, "flags": [{"t": 1.0}, {"t": 2.0}, {"t": 30.0}]}


def test_vl_summary_counts_only_flags_in_the_span() -> None:
    assert qa.vl_summary({"vl": VL}, 0.5, 2.0) == {
        "model": "m",
        "frames": 4,
        "bad": 2,
        "flags": [{"t": 1.0}, {"t": 2.0}],
    }
    assert qa.vl_summary({"vl": VL}, 10.0, 5.0)["bad"] == 0


@pytest.mark.parametrize("path", [None, {}, {"vl": None}, {"vl": {"model": "m", "frames": 0}}])
def test_vl_summary_is_none_without_a_usable_record(path) -> None:
    assert qa.vl_summary(path, 0.0, 10.0) is None


def test_vl_bad_frames_fail_a_clip_above_the_limit() -> None:
    frames = [rec(i / 2, []) for i in range(40)]
    ok = qa.aggregate_clip(frames, 2.0, PAN_OK, None, TH, {"frames": 4, "bad": 1})
    assert ok["pass"] is True
    bad = qa.aggregate_clip(frames, 2.0, PAN_OK, None, TH, {"frames": 4, "bad": 2})
    assert bad["pass"] is False
    assert bad["fails"] == ["vl 2/4 frames bad"]
    assert qa.aggregate_clip(frames, 2.0, PAN_OK, None, TH)["pass"] is True


def test_aggregate_edit_is_duration_weighted() -> None:
    clips = [
        {
            "duration": 30.0,
            "score": 100.0,
            "pass": True,
            "share": {"occluded": 0.0, "subject_present": 1.0},
            "runs": {"occl_close": 0.0},
            "pan": {"speed_p95": 10.0, "speed_max": 20.0, "jerk_p95": 5.0, "min_shot_s": 30.0},
            "horizon": {"p95": 0.5, "max": 1.0},
        },
        {
            "duration": 10.0,
            "score": 60.0,
            "pass": False,
            "share": {"occluded": 0.2, "subject_present": None},
            "runs": {"occl_close": 1.5},
            "pan": None,
            "horizon": None,
        },
    ]
    e = qa.aggregate_edit(clips)
    assert e["score"] == pytest.approx(90.0)
    assert e["passed"] == 1
    assert e["pass_share"] == 0.5
    assert e["share"]["occluded"] == pytest.approx(0.05)
    assert e["share"]["subject_present"] == 1.0
    assert e["longest_occl_close_run_s"] == 1.5
    assert e["pan_max"] == 20.0
    assert e["horizon_p95_max"] == 0.5


# --------------------------------------------------------------------------- inputs + JSON
def test_find_inputs_preview_folder(tmp_path: Path) -> None:
    d = tmp_path / "director"
    d.mkdir()
    (d / "001_a.mp4").write_bytes(b"")
    (d / "001_a.json").write_text(json.dumps({**make_path(), "segment": {"start": 12.5}}))
    (d / "002_b.mp4").write_bytes(b"")  # no path: skipped
    items = qa.find_inputs(d)
    assert [i["file"] for i in items] == ["001_a.mp4"]
    assert items[0]["offset"] == 12.5
    assert items[0]["path"]["keys"]


def test_find_inputs_clips_folder(tmp_path: Path) -> None:
    d = tmp_path / "clips"
    d.mkdir()
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps(make_path()))
    (d / "001_x.mp4").write_bytes(b"")
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "clips": [
                    {
                        "file": "001_x.mp4",
                        "start": 3.0,
                        "kind": "laughter",
                        "pano": {"path_file": str(pf), "mode": "dfisheye", "cmd_every": 2},
                    }
                ]
            }
        )
    )
    items = qa.find_inputs(d)
    assert items[0]["offset"] == 3.0
    assert items[0]["kind"] == "laughter"
    assert items[0]["path"]["keys"]


def test_run_qa_json_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "preview"
    d.mkdir()
    (d / "001_a.mp4").write_bytes(b"")
    vl = {"model": "m", "frames": 3, "flags": [{"t": 3.0}, {"t": 9.0}]}  # 2nd is outside the clip
    path = {**make_path(t1=30.0), "segment": {"start": 2.0}, "vl": vl}
    (d / "001_a.json").write_text(json.dumps(path))
    n = 8
    ts = np.arange(n) / 2.0
    frames = np.full((n, 36, 64, 3), 128, np.uint8)
    frames[:, :, ::2] = 0  # contrast, so nothing is low-info
    det = np.array([[i, 1, 0.99, 0.4, 0.3, 0.6, 0.95] for i in range(n)], np.float32)
    det[1] = [1, 1, 0.99, 0.0, 0.1, 0.8, 1.0]  # frame 1: close + edge cut

    monkeypatch.setattr(V, "VisualModels", Models)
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
    monkeypatch.setattr(F, "probe", lambda p: SimpleNamespace(duration=4.0))
    rep = qa.run_qa(d, json_only=True)
    out = tmp_path / "preview_qa" / "qa.json"
    st = out.stat()  # recorded as written: <dir>_qa is Cutpoint's folder
    assert written.recorded(out.parent)[path_key(out.name, out.parent)] == {
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data) >= {"version", "source_dir", "mode", "thresholds", "clips", "edit"}
    assert data["mode"] == "rendered"
    assert data["thresholds"]["occl_zs"] == TH.occl_zs
    c = data["clips"][0]
    assert set(c) >= {
        "file",
        "kind",
        "duration",
        "share",
        "runs",
        "pan",
        "horizon",
        "beauty_mean",
        "score",
        "pass",
        "flags",
        "frames",
    }
    assert c["file"] == "001_a.mp4"
    assert c["beauty_mean"] == pytest.approx(0.4)
    assert c["horizon"] is None  # no cached IMU orientation
    assert c["frames"][1]["flags"] == ["too_close", "edge_cut"]
    assert set(c["frames"][0]) >= {"t", "target", "flags", "subj", "occl_zs", "lowinfo_zs"}
    assert {"what": "too_close", "t0": 0.5, "t1": 1.0} in c["flags"]
    assert c["pan"]["speed_p95"] == pytest.approx(10.0, abs=0.2)
    assert data["edit"]["clips"] == 1
    assert c["vl"] == {"model": "m", "frames": 3, "bad": 1, "flags": [{"t": 3.0}]}
    assert (data["edit"]["vl_checked"], data["edit"]["vl_bad"]) == (1, 1)
    assert rep["sheets"] == []


def write_manifest(d: Path, pano: dict, start: float = 3.0) -> None:
    d.mkdir(exist_ok=True)
    (d / "001_x.mp4").write_bytes(b"")
    (d / "manifest.json").write_text(
        json.dumps({"clips": [{"file": "001_x.mp4", "start": start, "pano": pano}]})
    )


@pytest.mark.parametrize(
    ("mode", "levelled", "expect"),
    [("sdk", False, True), ("sdk", True, False), ("sdk", None, False), ("dfisheye", None, True)],
)
def test_sdk_horizon_only_when_imu_levelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    levelled,
    expect: bool,
) -> None:
    """As the render recorded it; an SDK record without ``levelled`` (an older export) gets
    no horizon check and a WARNING to export the clips again. Dual fisheye is always
    levelled with our IMU track: no WARNING."""
    eq = tmp_path / "033.equirect.mp4"
    eq.write_bytes(b"")
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps({**make_path(t1=30.0), "source": str(tmp_path / "src.lrv")}))
    d = tmp_path / "clips"
    rec = {"path_file": str(pf), "mode": mode, "inputs": [str(eq)], "cmd_every": 2}
    write_manifest(d, rec if levelled is None else {**rec, "levelled": levelled})
    orient = _rolling(np.zeros(900))
    seen = []
    monkeypatch.setattr(G, "load_orientation", lambda src: seen.append(src) or orient)
    with caplog.at_level("WARNING"):
        item = qa.find_inputs(d)[0]
    assert ("export the clips again" in caplog.text) is (mode == "sdk" and levelled is None)
    assert item["imu_levelled"] is expect
    roll = qa.horizon(item, np.array([5.0, 6.0]))
    assert (roll is not None) is expect
    if expect:
        assert seen == [tmp_path / "src.lrv"]


def test_missing_path_file_is_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    d = tmp_path / "clips"
    write_manifest(d, {"path_file": str(tmp_path / "gone.json"), "mode": "dfisheye"})
    with caplog.at_level("WARNING"):
        item = qa.find_inputs(d)[0]
    assert item["path_missing"] is True
    assert item["path"] is None
    assert "not found" in caplog.text


def test_run_qa_skips_failing_clip_resolves_dot_and_clears_sheets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Also: a QA folder of an older version (no record) is taken over once, with an INFO."""
    caplog.set_level("INFO", logger="cutpoint")
    d = tmp_path / "preview"
    d.mkdir()
    (d / "001_a.json").write_text(json.dumps({**make_path(), "segment": {"start": 0.0}}))
    (d / "001_a.mp4").write_bytes(b"")
    out = tmp_path / "preview_qa"
    out.mkdir()
    (out / "flagged_01.jpg").write_bytes(b"old")
    (out / "flagged_notes.jpg").write_bytes(b"mine")  # not a name 360 qa gives: stays
    (out / "flagged_01-1.jpg").write_bytes(b"mine")  # 360 qa numbers from -2: stays
    (out / "edge_gap.json").write_bytes(b"{}")  # compared the old qa.json: goes with it

    def boom(video, fps, size):
        raise E.FFmpegError("decode failed")

    monkeypatch.setattr(V, "VisualModels", Models)
    monkeypatch.setattr(qa, "decode", boom)
    monkeypatch.chdir(d)
    rep = qa.run_qa(Path(), json_only=True)
    assert rep["out_dir"] == str(out)
    assert rep["clips"] == []
    assert rep["skipped"] == [{"file": "001_a.mp4", "error": "decode failed"}]
    assert not (out / "flagged_01.jpg").exists()
    assert not (out / "edge_gap.json").exists()
    assert (out / "flagged_notes.jpg").read_bytes() == b"mine"
    assert (out / "flagged_01-1.jpg").read_bytes() == b"mine"
    assert "Kept flagged_notes.jpg" in caplog.text
    assert json.loads((out / "qa.json").read_text(encoding="utf-8"))["skipped"]
    assert f"{out} was made by an older version of Cutpoint" in caplog.text
    assert path_key("qa.json", out) in written.recorded(out)  # recorded from now on
    sub = d / "sub"
    sub.mkdir()
    monkeypatch.chdir(sub)
    rep = qa.run_qa(Path(".."), json_only=True)
    assert Path(rep["out_dir"]) == tmp_path / "preview_qa"
    assert rep["source_dir"] == str(d)


# --------------------------------------------------------------------------- render info (#11)
def full_rec(t: float, flags: list[str]) -> dict:
    """A frame record with every :data:`qa.FRAME_KEYS` key."""
    extra = {"self": [], "boxes": [], "occl_zs": 0.0, "lowinfo_zs": 0.0, "gray_std": 0.2}
    return {**rec(t, flags), **extra, "roll": None}


def test_find_inputs_records_how_each_clip_was_rendered(tmp_path: Path) -> None:
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps({**make_path(), "selected": {"start": 4.0, "end": 9.0}}))
    eq = "D:\\stitched\\VID_001.equirect.mp4"  # recorded on Windows
    sdk = {"path_file": str(pf), "mode": "sdk", "inputs": [eq], "cmd_every": 2}
    d = tmp_path / "clips"
    write_manifest(d, {**sdk, "levelled": True, "flowstate": None})
    item = qa.find_inputs(d)[0]
    got = {k: item[k] for k in qa.RENDER_KEYS}
    assert got == {
        "mode": "sdk",
        "imu_levelled": False,
        "levelled": True,
        "flowstate": None,
        "input": "VID_001.equirect.mp4",
        "cmd_every": 2,
    }
    r = qa.clip_record(item, 1.0, [full_rec(0.0, []), full_rec(0.5, [])], 2.0, None, None, TH)
    assert {k: r[k] for k in qa.RENDER_KEYS} == got
    assert (r["segment"], r["selected"]) == (None, [4.0, 9.0])
    # an older manifest (no levelled / flowstate): unknown, the mode alone decides
    old = {"path_file": str(pf), "mode": "dfisheye", "inputs": ["/x/VID_00_001.insv"]}
    write_manifest(d, old)
    item = qa.find_inputs(d)[0]
    assert (item["mode"], item["imu_levelled"], item["levelled"], item["flowstate"]) == (
        "dfisheye",
        True,
        None,
        None,
    )
    assert (item["input"], item["cmd_every"]) == ("VID_00_001.insv", None)


@pytest.mark.parametrize(
    ("source", "mode", "name"),
    [
        ("C:\\x3\\LRV_20240824_101500_11_001.lrv", "proxy", "LRV_20240824_101500_11_001.lrv"),
        ("/x3/VID_20240824_101500_00_001.insv", "dfisheye", "VID_20240824_101500_00_001.insv"),
    ],
)
def test_previews_record_the_proxy_they_render(tmp_path: Path, source, mode, name) -> None:
    d = tmp_path / "director"
    d.mkdir()
    (d / "001_a.mp4").write_bytes(b"")
    (d / "001_a.json").write_text(
        json.dumps({**make_path(), "source": source, "segment": {"start": 1.0, "end": 9.0}})
    )
    item = qa.find_inputs(d)[0]
    assert {k: item[k] for k in qa.RENDER_KEYS} == {
        "mode": mode,
        "imu_levelled": True,
        "levelled": False,
        "flowstate": False,
        "input": name,
        "cmd_every": 1,
    }
    r = qa.clip_record(item, 1.0, [full_rec(0.0, [])], 2.0, None, None, TH)
    assert (r["mode"], r["segment"], r["selected"]) == (mode, [1.0, 9.0], None)


def test_aggregate_edit_breaks_edge_cut_down_by_mode_and_self_method() -> None:
    def clip(mode, method, edge: list[bool]) -> dict:
        item = {"file": "x.mp4", "kind": None, "offset": 0.0, "path": None, "mode": mode}
        recs = [full_rec(k / 2, ["edge_cut"] if e else []) for k, e in enumerate(edge)]
        return qa.clip_record(item, len(edge) / 2, recs, 2.0, None, None, TH, None, method)

    clips = [
        clip("proxy", "cone+clip", [True, False, False, False]),
        clip("sdk", "clip", [True, True, False, False]),
        clip("sdk", "clip", [False, False, False, False]),
    ]
    old = {k: v for k, v in clip(None, None, [True, True]).items() if k not in qa.RENDER_KEYS}
    e = qa.aggregate_edit([*clips, old])
    assert e["by_mode"] == {
        "proxy": {"clips": 1, "frames": 4, "duration": 2.0, "edge_cut": 0.25},
        "sdk": {"clips": 2, "frames": 8, "duration": 4.0, "edge_cut": 0.25},
        "unknown": {"clips": 1, "frames": 2, "duration": 1.0, "edge_cut": 1.0},  # older qa.json
    }
    assert e["by_self_method"]["clip"] == e["by_mode"]["sdk"]
    assert e["by_self_method"]["cone+clip"]["edge_cut"] == 0.25
    assert e["share"]["edge_cut"] == pytest.approx((0.5 + 1.0 + 1.0) / 7, abs=1e-3)


def test_visual_data_from_frames_assembles_batches() -> None:
    calls = []

    class FakeModels:
        def run(self, frames: np.ndarray):
            calls.append(len(frames))
            b = len(frames)
            emb = np.ones((b, 3, 768), np.float16)
            dets = [np.array([[1, 0.9, 0.1, 0.2, 0.3, 0.4]]) for _ in range(b)]
            be = []
            for j in range(b):
                v = np.full((1, 768), np.nan if (sum(calls[:-1]) + j) % 2 else 0.5, np.float32)
                be.append(v)
            return emb, dets, be

    ts = [0.0, 0.5, 1.0, 1.5, 2.0]
    frames = [np.zeros((4, 4, 3), np.uint8)] * 5
    data = V.visual_data_from_frames(FakeModels(), ts, frames, batch=2)
    assert calls == [2, 2, 1]
    assert data.det[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert data.t.tolist() == ts
    assert data.emb.shape == (5, 3, 768)
    assert data.box_idx.tolist() == [0, 2, 4]  # frames whose crop was embedded
    assert data.box_emb.shape == (3, 768)
    assert data.meta["frames"] == 5
    with pytest.raises(ValueError, match="at least one frame"):
        V.visual_data_from_frames(FakeModels(), [], [])


KEY = {"t": 0.0, "yaw": 0.0, "pitch": 0.0, "fov": 80.0}


def test_load_path_accepts_a_bom(tmp_path):
    p = tmp_path / "path.json"
    p.write_text(json.dumps({"keys": [KEY]}), encoding="utf-8-sig")  # PowerShell 5.1: a BOM
    assert qa.load_path(str(p)) == {"keys": [KEY]}
    assert qa.load_path(None) is None


def test_load_path_refuses_an_unusable_hand_edited_path(tmp_path, caplog):
    """A215: a path without keys is no path (a WARNING), not a numpy error later."""
    p = tmp_path / "path.json"
    p.write_text('{"keys": []}', encoding="utf-8")
    assert qa.load_path(str(p)) is None
    assert "not a usable camera path ('keys' must be a non-empty list)" in caplog.text


# --------------------------------------------------------------------------- wearer cone
def _cone_item(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> tuple[dict, float]:
    """A still, IMU-levelled clip whose view looks 60 deg of yaw right of the wearer; returns the
    QA item and the frame x of the wearer axis (left part of the frame)."""
    from cutpoint.pano import views as VW  # noqa: PLC0415
    from cutpoint.pano.render import stabilised_r_vw  # noqa: PLC0415
    from pano_helpers import make_views  # noqa: PLC0415

    orient = _rolling(np.zeros(900))
    r_vw = stabilised_r_vw(orient, np.array([60]), 0.7, 0.5)[0]
    wy, wp = (float(v) for v in G.ray_yaw_pitch(r_vw.T @ G.WEARER_V))
    keys = [
        {"t": float(t), "yaw": wy + 60.0, "pitch": wp, "fov": 86.0, "target": "friend"}
        for t in np.arange(0.0, 10.01, 0.5)
    ]
    src = str(tmp_path / f"{name}.lrv")
    path = {"keys": keys, "cuts": [], "segment": {"start": 1.0, "end": 9.0}, "source": src}
    monkeypatch.setattr(G, "load_orientation", lambda s: orient if str(s) == src else None)
    pv = make_views({}, source=src)  # too few boxes: the default wearer axis
    monkeypatch.setattr(VW, "load_views", lambda s, params=None: pv if str(s) == src else None)
    item = {
        "file": f"{name}.mp4",
        "video": tmp_path / f"{name}.mp4",
        "offset": 2.0,
        "kind": None,
        "path": path,
        "path_missing": False,
        "mode": "dfisheye",
        "imu_levelled": True,
        "commands": None,
    }
    rot = qa.render_rotations(item, orient, np.array([2.0]))[0][0]
    d = rot.T @ G.WEARER_V
    x = (d[0] / d[2] / math.tan(math.radians(43.0)) + 1) / 2
    return item, float(x)


def test_wearer_cone_tags_the_wearer_at_the_edge_as_self(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item, wx = _cone_item(tmp_path, monkeypatch, "cone")
    assert 0.0 < wx < 0.2  # the wearer axis lands near the left edge
    wearer = [0, 1, 0.99, 0.0, 0.25, wx + 0.06, 0.85]  # head / goggles there
    friend = [1, 1, 0.99, 0.88, 0.25, 1.0, 0.85]  # ~80 deg from the wearer, at the right edge
    det = np.array([wearer, friend], float)
    is_self = qa.cone_self(item, det, np.array([2.0, 2.5]))
    assert is_self.tolist() == [True, False]

    def flags(sel: np.ndarray) -> list[list[str]]:
        recs = qa.frame_flags(
            det,
            sel,
            2,
            gray_std=np.full(2, 0.2),
            occl_zs=np.zeros(2),
            lowinfo_zs=np.zeros(2),
            targets=["friend"] * 2,
            roll=None,
            th=TH,
        )
        return [r["flags"] for r in recs]

    assert flags(is_self) == [[], ["edge_cut"]]  # the wearer is no edge cut ...
    assert flags(np.zeros(2, bool)) == [["edge_cut"], ["edge_cut"]]  # ... untagged it is


class _Stub:
    """Fake models for :func:`qa.qa_clip`: ``det`` on every call, CLIP self calls counted."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, det: np.ndarray, n: int) -> None:
        self.clip_calls = 0
        ts = np.arange(n) / 2.0
        frames = np.full((n, 36, 64, 3), 128, np.uint8)
        frames[:, :, ::2] = 0

        def self_boxes(data, rules=None):
            self.clip_calls += 1
            return np.zeros(len(data.det), bool)

        monkeypatch.setattr(qa, "decode", lambda video, fps, size: (ts, frames))
        monkeypatch.setattr(
            V,
            "visual_data_from_frames",
            lambda m, t, f: VisualData(t=t, emb=np.zeros((n, 3, 768), np.float16), det=det),
        )
        monkeypatch.setattr(V, "self_boxes", self_boxes)
        monkeypatch.setattr(V, "prompt_score", lambda emb, pos, neg, models=None: np.zeros((n, 3)))
        monkeypatch.setattr(V, "frame_scores", lambda data, models=None: {})
        monkeypatch.setattr(V, "beauty_score", lambda sc: np.full(n, 0.4))
        monkeypatch.setattr(F, "probe", lambda p: SimpleNamespace(duration=n / 2.0))


def test_qa_clip_uses_the_cone_with_a_path_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item, wx = _cone_item(tmp_path, monkeypatch, "rec")
    det = np.array([[i, 1, 0.99, 0.0, 0.25, wx + 0.06, 0.85] for i in range(4)])
    stub = _Stub(monkeypatch, det, 4)
    c = qa.qa_clip(item, Models(), 2.0, (64, 36), TH)
    assert c["self_method"] == "cone+clip"  # CLIP still runs; a box either tags is self
    assert stub.clip_calls == 1
    assert c["self_tags"] == {"cone": 4, "clip": 0}
    assert c["share"]["edge_cut"] == 0.0
    assert (c["offset"], c["segment"]) == (2.0, [1.0, 9.0])


@pytest.mark.parametrize("why", ["no_path", "no_source", "flowstate", "no_views"])
def test_qa_clip_falls_back_to_clip_without_a_usable_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    from cutpoint.pano import views as VW  # noqa: PLC0415

    item, wx = _cone_item(tmp_path, monkeypatch, f"fb_{why}")
    if why == "no_path":
        item["path"] = None
    elif why == "no_source":
        item["path"] = {**item["path"], "source": ""}
    elif why == "flowstate":
        item["imu_levelled"] = False
    else:
        monkeypatch.setattr(VW, "load_views", lambda s, params=None: None)
    det = np.array([[i, 1, 0.99, 0.0, 0.25, wx + 0.06, 0.85] for i in range(4)])
    stub = _Stub(monkeypatch, det, 4)
    c = qa.qa_clip(item, Models(), 2.0, (64, 36), TH)
    assert c["self_method"] == "clip"
    assert stub.clip_calls == 1
    assert c["self_tags"] == {"cone": None, "clip": 0}
    assert c["share"]["edge_cut"] == 1.0  # the CLIP stub calls nobody self


def test_clip_self_tags_still_count_with_the_cone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cone | clip: a box only CLIP calls self (here the friend at the right edge) stays
    self next to the cone's wearer."""
    item, wx = _cone_item(tmp_path, monkeypatch, "union")
    det = np.array([[0, 1, 0.99, 0.0, 0.25, wx + 0.06, 0.85], [1, 1, 0.99, 0.88, 0.25, 1.0, 0.85]])
    _Stub(monkeypatch, det, 2)
    monkeypatch.setattr(V, "self_boxes", lambda data, rules=None: np.array([False, True]))
    c = qa.qa_clip(item, Models(), 2.0, (64, 36), TH)
    assert c["self_tags"] == {"cone": 1, "clip": 1}
    assert c["share"]["edge_cut"] == 0.0


def test_360_qa_json_has_the_edge_cut_breakdowns(home, monkeypatch, capsys) -> None:
    """#11: --json outputs carry the edit's by_mode and by_self_method ({} without clips)."""
    from conftest import run_json  # noqa: PLC0415

    qa_dir = home / "projects" / "trip" / "clips"
    qa_dir.mkdir(parents=True)
    by_mode = {"sdk": {"clips": 1, "frames": 4, "duration": 2.0, "edge_cut": 0.25}}
    by_self = {"clip": by_mode["sdk"]}
    edit = {"score": 80.0, "by_mode": by_mode, "by_self_method": by_self}
    clip = {"file": "001_a.mp4", "score": 80.0, "pass": True, "fails": []}

    def run_qa(d: Path, fps: float, size, json_only: bool) -> dict:
        out = {"mode": "rendered", "out_dir": str(d.with_name("clips_qa")), "sheets": []}
        return {**out, "clips": [clip] if edit else [], "skipped": [], "edit": edit}

    monkeypatch.setattr(qa, "run_qa", run_qa)
    monkeypatch.setattr(qa, "log_report", lambda report: None)
    monkeypatch.setattr("cutpoint.pano.cli._require_detector", lambda: None)
    code, doc = run_json(capsys, ["360", "qa", "projects/trip/clips", "--json-only"])
    assert code == 0
    assert (doc["outputs"]["by_mode"], doc["outputs"]["by_self_method"]) == (by_mode, by_self)
    edit = {}  # no clip checked: aggregate_edit has no breakdowns
    code, doc = run_json(capsys, ["360", "qa", "projects/trip/clips", "--json-only"])
    assert (doc["outputs"]["by_mode"], doc["outputs"]["by_self_method"]) == ({}, {})


def test_overview_tiles_give_the_path_yaw_and_pitch() -> None:
    """``360 check`` is gone (S-43): the QA overview captions carry its yaw and pitch."""
    keys = [
        {"t": t, "yaw": 190.0, "pitch": -10.0, "fov": 90.0, "target": "friend"} for t in (10, 20)
    ]
    frames = [{"t": 0.0}, {"t": 4.0}]
    assert qa._views({"keys": keys}, 10.0, frames) == [" y-170 p-10"] * 2  # yaw wrapped
    assert qa._views(None, 10.0, frames) == ["", ""]


def test_score_penalises_tilt_and_dark_like_the_other_flags() -> None:
    """The pass rule fails a dark frame; the score used to ignore tilt and dark."""
    clean = [rec(i / 2, []) for i in range(40)]
    base = qa.aggregate_clip(clean, 2.0, PAN_OK, None, TH)["score"]
    for flag, weight in (("tilt", TH.w_tilt), ("dark", TH.w_dark)):
        frames = [rec(i / 2, [flag] if i < 10 else []) for i in range(40)]
        score = qa.aggregate_clip(frames, 2.0, PAN_OK, None, TH)["score"]
        assert score == pytest.approx(base - 100 * weight * 0.25, abs=0.1) or score == 0.0, flag
    assert (TH.w_tilt, TH.w_dark) == (1.0, 2.0)


def test_a_friends_edge_cut_is_not_hidden_by_a_small_self_box_inside_it() -> None:
    """E36: only the wearer's duplicate box (about the size of the self box) is left out."""
    rows = np.array(
        [
            [0, 1, 0.9, 0.00, 0.00, 0.40, 1.00, 0, 0, 0, 0],  # a friend at the left edge
            [0, 1, 0.9, 0.05, 0.50, 0.15, 0.80, 0, 0, 0, 0],  # a small self box inside it
        ]
    )
    sel = np.array([False, True])
    assert qa.edge_candidates(rows, sel, TH).tolist() == [True, False]
    rows[0, 3:7] = [0.04, 0.45, 0.17, 0.85]  # a box the size of the self box: its duplicate
    assert qa.edge_candidates(rows, sel, TH).tolist() == [False, False]


def test_a_recorded_qa_json_changed_since_refuses_the_run_before_any_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = tmp_path / "preview"
    d.mkdir()
    (d / "001_a.json").write_text(json.dumps({**make_path(), "segment": {"start": 0.0}}))
    (d / "001_a.mp4").write_bytes(b"")
    out = tmp_path / "preview_qa"
    out.mkdir()
    written.save_recorded(out / "qa.json", b"{}", always=True)
    qa._save_sheet(out / "flagged_01.jpg", b"jpeg")
    (out / "qa.json").write_text('{"mine": 1}', encoding="utf-8")  # edited by the user

    def no_work(*_a, **_k):
        raise AssertionError("no QA may run")

    monkeypatch.setattr(V, "VisualModels", no_work)
    monkeypatch.setattr(qa, "decode", no_work)
    monkeypatch.setattr(qa, "ensure_horizon_tracks", no_work)
    with pytest.raises(E.UserError, match=r"Cannot replace qa\.json in .*not as Cutpoint wrote it"):
        qa.run_qa(d, json_only=True)
    assert (out / "qa.json").read_text(encoding="utf-8") == '{"mine": 1}'
    assert (out / "flagged_01.jpg").read_bytes() == b"jpeg"  # nothing deleted either


def _old_report(d: Path, mode: str) -> bytes:
    rep = {"version": 1, "source_dir": str(d), "mode": mode, "fps": 2.0,
           "thresholds": asdict(TH), "clips": [], "edit": {}}  # fmt: skip
    return json.dumps(rep).encode("utf-8")


@pytest.fixture
def qa_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A preview folder with an empty ``<dir>_qa`` and a ``--paths`` report; ``run(step)``
    runs ``360 qa`` (``"qa"``, decoding fails: no clip) or ``--compare`` (``"compare"``)."""
    d = tmp_path / "preview"
    d.mkdir()
    (d / "001_a.json").write_text(json.dumps({**make_path(), "segment": {"start": 0.0}}))
    (d / "001_a.mp4").write_bytes(b"")
    out, paths = tmp_path / "preview_qa", tmp_path / "preview_paths_qa" / "qa.json"
    paths.parent.mkdir()
    paths.write_bytes(_old_report(d, "paths"))
    out.mkdir()

    def boom(video, fps, size):
        raise E.FFmpegError("decode failed")

    monkeypatch.setattr(V, "VisualModels", Models)
    monkeypatch.setattr(qa, "decode", boom)

    def run(step: str) -> None:
        if step == "qa":
            qa.run_qa(d, json_only=True)
        else:
            QC.run_compare(d, out / "qa.json", paths)

    return SimpleNamespace(d=d, out=out, run=run)


@pytest.mark.parametrize(
    ("state", "steps", "refused"),
    [
        ("older", ["qa", "compare"], None),  # an older version's folder, `360 qa` first
        ("older", ["compare", "qa", "compare"], None),  # the same, `--compare` first
        ("late_record", ["compare"], "edge_gap.json"),  # left out of a record: the user's
    ],
)
def test_qa_and_compare_take_over_an_older_folder_in_either_order(
    qa_pair, caplog, state, steps, refused
) -> None:
    """Review F1 (#2053): whichever ran first after the upgrade, the other refused the file an
    older Cutpoint wrote, for good. A report a record leaves out stays the user's (F5)."""
    caplog.set_level("INFO", logger="cutpoint")
    out = qa_pair.out
    if state == "older":
        (out / "qa.json").write_bytes(_old_report(qa_pair.d, "rendered"))
        (out / "flagged_01.jpg").write_bytes(b"old sheet")
    else:
        written.save_recorded(out / "qa.json", _old_report(qa_pair.d, "rendered"), always=True)
    (out / "edge_gap.json").write_bytes(b"{}")  # unrecorded
    if refused:
        with pytest.raises(E.UserError, match=f"Cannot replace {refused}"):
            qa_pair.run(steps[0])
        assert (out / refused).read_bytes() == b"{}"
        return
    for step in steps:  # none refuses
        qa_pair.run(step)
    for name in ("qa.json", "edge_gap.json"):
        st, stamp = (out / name).stat(), written.recorded(out).get(path_key(name, out))
        assert stamp == {"size": st.st_size, "mtime_ns": st.st_mtime_ns}, name
    assert sorted(p.name for p in out.iterdir()) == [
        ".cutpoint-written.json",
        "edge_gap.json",
        "qa.json",
    ]
    assert "older version of Cutpoint" in caplog.text


@pytest.mark.parametrize(
    ("edited", "between", "refusing"),
    [
        ("edge_gap.json", "qa", "compare"),
        ("qa.json", "compare", "qa"),
    ],
)
def test_a_report_the_user_edited_stays_theirs_after_the_other_command_runs(
    qa_pair, edited, between, refusing
) -> None:
    """Review F5 (#2053): the other command's record write drops the edited file's entry; the
    file must still never be replaced."""
    qa_pair.run("qa")
    qa_pair.run("compare")  # both reports written and recorded
    path = qa_pair.out / edited
    mine = json.dumps({**json.loads(path.read_text(encoding="utf-8")), "note": "mine"})
    path.write_text(mine, encoding="utf-8")  # still a report --compare reads
    qa_pair.run(between)
    with pytest.raises(E.UserError, match=f"Cannot replace {edited} in .*so it is yours"):
        qa_pair.run(refusing)
    assert path.read_text(encoding="utf-8") == mine
    assert path_key(edited, qa_pair.out) not in written.recorded(qa_pair.out)  # entry dropped
