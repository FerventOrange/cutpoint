"""The 360 forward axis (yaw 0) of an upright clip: :func:`geometry.forward_axis`, the
view layer's ``r_vw`` and the renderer's ``stabilised_r_vw`` in its frame, and the caches
that depend on it (views, director paths). Synthetic IMU fused by ``geometry.fuse``."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cutpoint import cache
from cutpoint.events import visual as V
from cutpoint.pano import cli as PC
from cutpoint.pano import geometry as G
from cutpoint.pano import render
from cutpoint.pano import views as VW
from cutpoint.pano.x3 import X3Clip
from pano_fakes import FAKE_TORCH, Models, Sampler, frames
from pano_helpers import rot, still_imu, swaying, write_orient, write_views

FPS, DUR = 30.0, 12.0  # the defaults of swaying()


# camera -> world at rest. Helmet: sky lens (-z) up, FORWARD_V along world +z.
HELMET = rot(0, [-90.0])[0]
# Upright, lenses horizontal: camera -y up, tipped 6 deg forward (|horizontal| of FORWARD_V
# ~0.1, as on the cruise footage).
UPRIGHT = rot(0, [6.0])[0]


def _display_yaw(o: G.Orientation, r_vw: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """World yaw (deg, unwrapped) of the display's forward ray at frames ``idx``."""
    f = np.einsum("kij,kj->ki", o.cam_to_world(idx) @ r_vw, np.tile([0.0, 0.0, 1.0], (len(idx), 1)))
    return np.degrees(np.unwrap(np.arctan2(f[:, 0], f[:, 2])))


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angles (deg) between rotation stacks ``a`` and ``b``."""
    cos = (np.trace(np.einsum("kji,kjl->kil", a, b), axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


IDX = np.arange(60, int(DUR * FPS) - 61)


# --------------------------------------------------------------------------- axis choice
def test_axis_choice() -> None:
    assert G.forward_axis(np.tile([0.0, 0.0, -1.0], (5, 1))) is G.FORWARD_V
    assert G.forward_axis(np.tile([0.0, -1.0, 0.0], (5, 1))) is G.LENS_V
    assert G.forward_axis(np.tile([0.0, 1.0, 0.0], (5, 1))) is G.LENS_V  # upside down
    assert G.forward_axis(np.tile([-1.0, 0.0, 0.0], (5, 1))) is G.FORWARD_V  # on its side
    assert G.forward_axis(np.zeros((0, 3))) is G.FORWARD_V
    # FORWARD_V 60 deg from vertical (|horizontal| 0.87): still the helmet axis
    tilt = np.array([0.0, math.sin(math.radians(60)), -math.cos(math.radians(60))])
    assert G.forward_axis(np.tile(tilt, (5, 1))) is G.FORWARD_V
    assert G.axis_name(G.FORWARD_V) == "-y" and G.axis_name(G.LENS_V) == "+z"


@pytest.mark.parametrize(("mount", "axis"), [(HELMET, "-y"), (UPRIGHT, "+z")])
def test_axis_choice_is_stable_under_sway(mount, axis) -> None:
    """One axis per clip from the median: a 25 deg sway does not flip it."""
    o = swaying(mount, turn_dps=20.0, sway_deg=25.0)
    assert o.forward_axis == axis
    for part in (slice(0, 120), slice(100, 220), slice(200, None)):
        assert G.axis_name(G.forward_axis(o.up[part])) == axis


# --------------------------------------------------------------------------- upright frames
def test_upright_turn_has_a_smooth_display_heading_in_both_frames() -> None:
    """Turning 30 deg/s while swaying: the display yaw follows the turn without jumps in the
    view layer's ``r_vw`` and the renderer's frame, and the two frames agree."""
    o = swaying(UPRIGHT, turn_dps=30.0, sway_deg=5.0)
    assert o.forward_axis == "+z" and o.meta["forward_axis"] == "+z"
    view = np.stack([o.r_vw(i / FPS) for i in IDX])
    rend = render.stabilised_r_vw(o, IDX, 1.0, 0.5)
    assert _angle(view, rend).max() < 2.0
    for r in (view, rend):
        yaw = _display_yaw(o, r, IDX)
        rate = np.polyfit(IDX / FPS, yaw, 1)[0]
        assert abs(abs(rate) - 30.0) < 1.5
        assert np.abs(np.diff(yaw) - np.diff(yaw).mean()).max() < 0.5  # deg per frame


def test_upright_still_camera_holds_its_view() -> None:
    """A swaying, not turning, upright camera: a fixed-yaw view stays put in the world
    (the forward axis near vertical spun it before)."""
    o = swaying(UPRIGHT, sway_deg=8.0)
    view = np.stack([o.r_vw(i / FPS) for i in IDX])
    # the view layer's gyro heading wobbles a few degrees with sway (3 deg on the helmet mount)
    assert np.ptp(_display_yaw(o, view, IDX)) < 6.0
    assert np.ptp(_display_yaw(o, render.stabilised_r_vw(o, IDX, 0.7, 0.5), IDX)) < 1.0


# --------------------------------------------------------------------------- helmet unchanged
def test_helmet_mount_matrices_are_unchanged() -> None:
    o = swaying(HELMET, turn_dps=30.0, sway_deg=15.0)
    assert o.fwd is G.FORWARD_V and "forward_axis" not in o.meta
    for i in IDX[::17]:
        before = G.level_matrix(o.up[i]) @ G.rot_y(o.heading[i] - o.heading_smooth[i])
        assert np.array_equal(o.r_vw(i / FPS), before)


def test_upright_axis_is_cached(home, tmp_path, monkeypatch) -> None:
    src = tmp_path / "up.lrv"
    src.write_bytes(b"x")
    o = swaying(UPRIGHT)
    monkeypatch.setattr(G, "fuse", lambda *a, **k: o)
    monkeypatch.setattr(G, "load_imu", lambda _p: (None, None, None))
    G.orientation(src, Path("i00"), FPS, len(o.t))
    assert G.cached_forward_axis(src) == "+z"
    assert G.load_orientation(src).meta["forward_axis"] == "+z"


# --------------------------------------------------------------------------- caches
@pytest.mark.parametrize(
    ("up", "meta", "valid"),
    [
        ([0.0, 0.0, -1.0], {}, True),  # helmet: as before
        ([0.0, -1.0, 0.0], {}, False),  # upright, computed before the fix
        ([0.0, -1.0, 0.0], {"forward_axis": "+z"}, True),
        ([0.0, 0.0, -1.0], {"forward_axis": "+z"}, False),
        ([0.0, -1.0, 0.0], {"forward_axis": "-z"}, False),  # this branch's first sign
    ],
)
def test_views_cache_follows_the_forward_axis(home, tmp_path, up, meta, valid) -> None:
    src = tmp_path / "clip.lrv"
    src.write_bytes(b"x")
    if up is not None:
        write_orient(src, up)
    write_views(src, {"source": str(src)} | meta)
    assert (VW.load_views(src) is not None) is valid
    assert VW.views_current(src) is valid


def test_views_sampled_on_a_track_lost_in_a_fall_are_not_used(home, tmp_path) -> None:
    """#1518: the view layer of a clip whose track is now levelled anew after a fall was
    sampled upside down; it counts only once recomputed on the new track."""
    src = tmp_path / "clip.lrv"
    src.write_bytes(b"x")
    o = swaying(HELMET)
    lost = [[6.0, 6.5]]
    path = G._orient_path(src)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = np.array(json.dumps(o.meta | {"gyro_lost": lost}))
    np.savez(path, t=o.t, up=o.up, heading=o.heading, heading_smooth=o.heading, q=o.q, meta=meta)
    write_views(src, {"source": str(src)})
    assert VW.load_views(src) is None and not VW.views_current(src)
    write_views(src, {"source": str(src), "gyro_lost": lost})
    assert VW.load_views(src) is not None and VW.views_current(src)


def test_views_sampled_on_a_track_with_a_hole_are_not_used(
    home, tmp_path, monkeypatch, caplog
) -> None:
    """#1867: the span of a hole in the IMU samples reaches the cached track, so the view
    layer from before it was levelled anew counts only once recomputed."""
    src = tmp_path / "clip.lrv"
    src.write_bytes(b"x")
    t, acc, gyr = still_imu(12.0)
    keep = (t <= 2.0) | (t >= 2.66)
    monkeypatch.setattr(G, "load_imu", lambda _p: (t[keep], acc[keep], gyr[keep]))
    G.orientation(src, Path("i00"), FPS, 300)
    lost = G.cached_gyro_lost(src)
    assert lost == [[2.0, 2.66]]
    write_views(src, {"source": str(src)})
    caplog.set_level("INFO", logger="cutpoint")
    assert VW.load_views(src) is None and not VW.views_current(src)
    assert "missing motion data" in caplog.text
    write_views(src, {"source": str(src), "gyro_lost": lost})
    assert VW.load_views(src) is not None and VW.views_current(src)


def test_a_views_meta_written_for_other_arrays_is_not_used(home, tmp_path) -> None:
    """A211: the arrays and their meta carry one token; an interrupted save leaves them
    apart, and the pair is not used. Files from before the token have it in neither."""
    src = tmp_path / "clip.lrv"
    src.write_bytes(b"x")
    path = VW.cache_path(src)
    write_views(src, {"source": str(src)})
    assert VW.load_views(src) is not None
    z = np.zeros(0)
    d = np.zeros((0, len(VW.DET_COLS)), np.float32)
    np.savez(path, t=z, emb=z, det=d, box_emb=z, box_idx=z, pair=np.array("new"))
    for meta_pair, ok in (("old", False), (None, False), ("new", True)):
        meta = {"source": str(src)} | ({"pair": meta_pair} if meta_pair else {})
        cache.save_json(path.with_suffix(".json"), meta)
        assert (VW.load_views(src) is not None) is ok
        assert VW.views_current(src) is ok


def test_views_current_agrees_with_load_views_without_reading_the_arrays(
    home, tmp_path, monkeypatch
) -> None:
    """A728: the presence check answers as load_views does on missing, damaged and
    incomplete files, from the archive's member list, pair token and member CRCs, never loading the arrays into numpy."""
    src = tmp_path / "clip.lrv"
    src.write_bytes(b"x")
    path = VW.cache_path(src)
    z = np.zeros(0)
    d = np.zeros((0, len(VW.DET_COLS)), np.float32)
    good = {"t": z, "emb": z, "det": d, "box_emb": z, "box_idx": z, "pair": np.array("p1")}

    def damaged(case: str) -> None:
        path.unlink(missing_ok=True)
        if case == "missing":
            return
        cache.save_npz(path, **good)
        if case == "truncated":
            path.write_bytes(path.read_bytes()[:40])
        elif case == "garbage":
            path.write_bytes(b"not an archive at all")
        elif case == "bad member":  # intact directory, one member's bytes damaged
            cache.save_npz(path, **good | {"emb": np.arange(500.0)})
            raw = bytearray(path.read_bytes())
            raw[raw.index(b"emb.npy") + 7 + 20] ^= 0xFF
            path.write_bytes(bytes(raw))
        elif case == "bad crc":  # stored bytes: only the CRC no longer matches
            cache.save_npz(path, compressed=False, **good | {"emb": np.arange(500.0)})
            raw = bytearray(path.read_bytes())
            raw[raw.index(b"emb.npy") + 7 + 20 + 200] ^= 0xFF
            path.write_bytes(bytes(raw))
        elif case == "no emb":
            cache.save_npz(path, **{k: v for k, v in good.items() if k != "emb"})

    path.parent.mkdir(parents=True, exist_ok=True)
    cache.save_json(path.with_suffix(".json"), {"source": str(src), "pair": "p1"})
    cases = {
        "missing": False,
        "truncated": False,
        "garbage": False,
        "bad member": False,
        "bad crc": False,
        "no emb": False,
        "ok": True,
    }
    for case, want in cases.items():
        damaged(case)
        assert (VW.load_views(src) is not None) is want, case
        assert VW.views_current(src) is want, case
    read: list[str] = []
    real = np.lib.npyio.NpzFile.__getitem__

    def spy(self, key):
        read.append(key)
        return real(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", spy)
    monkeypatch.setattr(cache, "load_npz", lambda p: pytest.fail("arrays decompressed"))
    assert VW.views_current(src) is True
    assert read == ["pair"]  # only the token, never the embeddings


def test_a_cached_track_records_its_axis_in_memory_only_when_upright(home, tmp_path) -> None:
    """Tracks cached before the fix have no ``forward_axis`` in their meta: it is added on
    load for an upright clip, never for a helmet one (whose meta stays as it was)."""
    for up, want in (([0.0, -1.0, 0.0], "+z"), ([0.0, 0.0, -1.0], None)):
        src = tmp_path / f"{want}.lrv"
        src.write_bytes(b"x")
        path = G._orient_path(src)
        path.parent.mkdir(parents=True, exist_ok=True)
        z = np.zeros(10, np.float32)
        ups = np.tile(np.float32(up), (10, 1))
        meta = np.array(json.dumps({"fps": 30.0}))
        np.savez(path, t=z, up=ups, heading=z, heading_smooth=z, q=z, meta=meta)
        assert G.load_orientation(src).meta.get("forward_axis") == want
        with np.load(path) as stored:
            assert json.loads(str(stored["meta"])) == {"fps": 30.0}


KEYS = [{"t": 1.0, "yaw": 0.0, "pitch": -5.0, "fov": 86.0}]  # a usable path (A215)


def test_director_reuse_key_has_the_axis_only_when_upright(tmp_path) -> None:
    seg = ("001", 1.0, 5.0, "people", False, {"a": 1})
    from cutpoint.pano.director import PATH_VERSION  # noqa: PLC0415

    base = {
        "version": PATH_VERSION,
        "clip": "001",
        "segment": {"start": 1.0, "end": 5.0},
        "kind": "people",
        "vertical": False,
        "params": {"a": 1},
        "keys": KEYS,
    }
    cache.save_json(tmp_path / "001_a.json", base)
    upright = {
        "clip": "002",
        "forward_axis": "+z",
        "wearer_model": G.UPRIGHT_WEARER,
    }
    cache.save_json(tmp_path / "002_b.json", base | upright)
    found = PC._reusable(tmp_path)
    assert PC._plan_key(*seg) in found
    now = PC._axis_key("+z", G.UPRIGHT_WEARER)
    assert PC._plan_key("002", *seg[1:], now) in found
    assert PC._plan_key("002", *seg[1:]) not in found  # planned upright, now default: re-plan


def test_director_reuse_key_follows_the_layers_the_path_was_planned_on(tmp_path) -> None:
    """A212: a path records the identity of the view, voice and orientation caches; once
    one is recomputed the key differs and the path is planned anew."""
    from cutpoint.pano.director import PATH_VERSION  # noqa: PLC0415

    seg = ("001", 1.0, 5.0, "people", False, {"a": 1})
    planned_on = {"dir": "d", "views": ["v.npz", 10, 1], "voice": None, "orient": None}
    path = {
        "version": PATH_VERSION,
        "clip": "001",
        "segment": {"start": 1.0, "end": 5.0},
        "kind": "people",
        "vertical": False,
        "params": {"a": 1},
        "keys": KEYS,
        "inputs": planned_on,
    }
    cache.save_json(tmp_path / "001_a.json", path)
    found = PC._reusable(tmp_path)
    assert PC._plan_key(*seg, None, None, planned_on) in found
    recomputed = planned_on | {"views": ["v.npz", 10, 2]}
    assert PC._plan_key(*seg, None, None, recomputed) not in found
    assert PC._plan_key(*seg) not in found


def test_layer_inputs_of_an_unreachable_source_is_none(tmp_path) -> None:
    assert PC._layer_inputs(str(tmp_path / "gone.lrv")) is None


# --------------------------------------------------------------------------- yaw 0 and meta
def test_upright_yaw_0_follows_the_10_lens() -> None:
    """Upright, still or turning: display yaw 0 is the ``_10_`` lens (camera +z), the
    ``_00_`` lens (-z) is behind."""
    for o in (swaying(UPRIGHT, sway_deg=8.0), swaying(UPRIGHT, turn_dps=30.0, sway_deg=5.0)):
        for t in IDX[::40] / FPS:
            r = o.r_vw(float(t))
            front, _ = G.ray_yaw_pitch(r.T @ np.array([0.0, 0.0, 1.0]))
            back, _ = G.ray_yaw_pitch(r.T @ np.array([0.0, 0.0, -1.0]))
            assert abs(front) < 10.0 and abs(abs(back) - 180.0) < 10.0


def test_a_stale_axis_in_the_meta_is_replaced() -> None:
    o = G.Orientation(
        t=np.zeros(3), up=np.tile([0.0, -1.0, 0.0], (3, 1)), heading=np.zeros(3),
        heading_smooth=np.zeros(3), meta={"fps": FPS, "forward_axis": "-z"},
    )  # fmt: skip
    assert o.meta["forward_axis"] == "+z"


# --------------------------------------------------------------------------- detector frame
def _upright_track(n: int = 600) -> G.Orientation:
    """An upright, tipped and turning track (``+z``)."""
    k = np.arange(n)
    up = np.stack([0.1 * np.sin(k / 50), -np.ones(n), 0.15 + 0.05 * np.cos(k / 70)], 1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    o = G.Orientation(t=k / FPS, up=up, heading=0.7 * k, heading_smooth=0.6 * k, meta={"fps": FPS})
    assert o.forward_axis == "+z"
    return o


def test_upright_views_are_sampled_in_the_clips_own_display_frame(
    home, tmp_path, monkeypatch
) -> None:
    """``compute_views`` on an upright clip: the det rows' yaw / pitch are display angles of
    the clip's own frame (their ray is ``r_vw(t) @ yaw_pitch_ray``), not those of another
    frame relabelled; the standard visual layer crops are the yaw 270 / 0 / 90 views."""
    rec = SimpleNamespace(built=[], closed=0, det_calls=0, embeds=[])
    monkeypatch.setitem(sys.modules, "torch", FAKE_TORCH)
    monkeypatch.setattr(G, "FisheyeSampler", Sampler)
    monkeypatch.setattr(V, "iter_frames", frames)
    lrv = tmp_path / "LRV_001.lrv"
    lrv.write_bytes(b"x")
    clip = X3Clip("001", "2026-01-01", "5.7k", str(lrv), [], frames=600, duration=20.0)
    p = VW.ViewParams(view_px=4, eq_width=32)
    o = _upright_track()
    pv = VW.compute_views(clip, Models(rec), p, o)
    assert len(pv.det) and len(pv.box_idx)
    assert pv.meta["forward_axis"] == "+z" and "det_frame" not in pv.meta
    for row in pv.det:
        t = float(pv.t[int(row[0])])
        want = o.r_vw(t) @ G.yaw_pitch_ray(float(row[3]), float(row[4]))
        assert np.allclose(row[8:11], want, atol=1e-4)
    src = tmp_path / "plus.lrv"
    src.write_bytes(b"x")
    with np.load(VW.write_standard_visual(src, pv)) as z:
        assert z["emb"].tobytes() == pv.emb[:, [6, 0, 2]].tobytes()


def test_upright_viterbi_ties_break_in_the_clips_own_frame() -> None:
    """Two equal vistas: the lowest display bin wins, whatever the forward axis (no
    ``-z``-frame tie-break any more)."""
    from cutpoint.pano import director as D  # noqa: PLC0415

    p = D.DirectorParams()
    nb = p.n_bins
    ys = np.zeros((20, nb))
    ys[:, [5, 30]] = 1.0  # an exact tie
    sg = {"yaw_score": ys, "selfie": np.full(20, -9.0), "centres": np.arange(nb) * 360.0 / nb}
    assert set(D._viterbi(sg, p).tolist()) == {5}
    swapped = sg | {"yaw_score": np.roll(ys, nb // 2, 1)}  # the same vistas, turned by 180 deg
    assert set(D._viterbi(swapped, p).tolist()) == {12}  # bins 23 and 12: still the lowest


def test_an_uncached_orientation_without_an_imu_file_says_so(tmp_path, monkeypatch):
    """A clip with no ``_00_.insv`` and no cached track gets a plain error, not a parser failure
    on the path ``"None"`` (#1548)."""
    monkeypatch.setattr(G, "_orient_path", lambda source: tmp_path / "orient.npz")
    with pytest.raises(ValueError, match=r"no _00_.insv"):
        G.orientation(tmp_path / "clip.lrv", None, 30.0, 100)
