"""360 moment preview rendering (#517): ``render_segment(progress=)``, the upright horizon of a
``level_forward`` preview, its margin and failure reasons, ``preview_key`` and an end-to-end
preview render (the ``preview_path`` kinds are tested in test_pano_candidates.py).

No models or footage except in the ``ffmpeg`` tests, which render a synthetic dual fisheye.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import pano_helpers as helpers
from conftest import media_info, needs_ffmpeg, remap
from cutpoint import cache, config
from cutpoint.ffmpeg_utils import find_tool, probe
from cutpoint.pano import candidates as C
from cutpoint.pano import director as D
from cutpoint.pano import geometry as G
from cutpoint.pano import project as P
from cutpoint.pano import render as R


def _dump(x) -> str:
    return json.dumps(x, sort_keys=True)


@pytest.fixture(autouse=True)
def cpu_render(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(R, "gpu_pass_for", lambda _path: None)


# --------------------------------------------------------------------------- upright
def test_upright_orientation_is_the_nominal_mount() -> None:
    o = R.upright_orientation(30.0, 5)
    assert len(o.q) == 5 and np.allclose(o.up, [0.0, 0.0, -1.0])
    rw = o.cam_to_world(np.array([0, 4]))
    assert np.allclose(rw @ np.array([0.0, 0.0, -1.0]), [0.0, -1.0, 0.0], atol=1e-6)  # sky up
    assert np.allclose(rw @ G.FORWARD_V, [0.0, 0.0, 1.0], atol=1e-6)  # heading 0
    assert np.allclose(o.r_vw(0.1), G.level_matrix(np.array([0.0, 0.0, -1.0])), atol=1e-6)


# --------------------------------------------------------------------------- orientation cache
@pytest.fixture
def imu_clip(home, tmp_path, monkeypatch):
    """A source file and a stubbed IMU read (counted): a still, upright camera."""
    src = tmp_path / "clip.lrv"
    src.write_bytes(b"x")
    reads: list[Path] = []
    t = np.arange(0.0, 2.0, 1e-3)
    acc = np.tile(G.M_IMU_TO_V @ np.array([0.0, 0.0, -G.G]), (len(t), 1))

    def load_imu(insv00):
        reads.append(insv00)
        return t, acc, np.zeros((len(t), 3))

    monkeypatch.setattr(G, "load_imu", load_imu)
    return src, reads


def test_orientation_cache_is_written_atomically(imu_clip, monkeypatch) -> None:
    src, reads = imu_clip
    o = G.orientation(src, Path("i00.insv"), 30.0, 60)
    npz = G._orient_path(src)
    assert npz.is_file() and not list(npz.parent.glob("*.tmp"))
    assert np.allclose(G.load_orientation(src).q, o.q, atol=1e-6)
    assert G.orientation(src, Path("i00.insv"), 30.0, 60) is not None and len(reads) == 1
    npz.unlink()

    def replace_fails(a, b):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cache.os, "replace", replace_fails)
    with pytest.raises(OSError, match="No space"):
        G.orientation(src, Path("i00.insv"), 30.0, 60)
    assert not npz.exists() and not list(npz.parent.glob("*.tmp"))  # nothing half-written


def test_the_orientation_track_keeps_its_meta_in_one_file(imu_clip) -> None:
    """A211: the meta is inside the ``.npz`` (no second file written after it); a track
    cached with the meta beside it is computed anew, and that old file removed."""
    src, reads = imu_clip
    npz = G._orient_path(src)
    npz.parent.mkdir(parents=True, exist_ok=True)
    z = np.zeros(60, np.float32)
    np.savez(npz, t=z, up=np.tile(np.float32([0, 0, -1]), (60, 1)), heading=z,
             heading_smooth=z, q=np.zeros((60, 4), np.float32))  # fmt: skip
    cache.save_json(npz.with_suffix(".json"), {"fps": 30.0, "q_offset_s": 0.25})
    assert G.load_orientation(src) is None
    o = G.orientation(src, Path("i00.insv"), 30.0, 60, q_offset_s=0.25)
    assert len(reads) == 1 and not npz.with_suffix(".json").exists()
    assert G.load_orientation(src).meta["q_offset_s"] == o.meta["q_offset_s"] == 0.25
    assert G.orientation(src, Path("i00.insv"), 30.0, 60, q_offset_s=0.25) is not None
    assert len(reads) == 1  # cached with its offset


def test_the_cached_track_is_read_once_per_file_version(imu_clip, monkeypatch) -> None:
    """A727: forward_yaw, wearer_view_mask and the QA load the track per use; the file is
    read again only once it is rewritten (another size or modification time)."""
    src, _ = imu_clip
    G.orientation(src, Path("i00.insv"), 30.0, 60)
    reads: list[Path] = []
    real = G._read_orientation
    monkeypatch.setattr(G, "_read_orientation", lambda p: reads.append(p) or real(p))
    first = G.load_orientation(src)
    assert G.load_orientation(src) is first and len(reads) == 1
    G.orientation(src, Path("i00.insv"), 30.0, 60, force=True)  # rewritten
    npz = G._orient_path(src)
    st = npz.stat()
    os.utime(npz, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert G.load_orientation(src) is not first and len(reads) == 2


def test_a_corrupt_orientation_cache_is_computed_anew(imu_clip) -> None:
    src, reads = imu_clip
    G.orientation(src, Path("i00.insv"), 30.0, 60)
    npz = G._orient_path(src)
    good = npz.read_bytes()
    npz.write_bytes(good[: len(good) // 2])  # a half-written file
    assert G.load_orientation(src) is None
    o = G.orientation(src, Path("i00.insv"), 30.0, 60)
    assert len(reads) == 2 and len(o.q) == 60
    assert G.load_orientation(src) is not None  # rewritten, readable again


# --------------------------------------------------------------------------- progress
class _Clock:
    """``render.time`` in a progress test: ``monotonic()`` moves only when the fake ffmpeg
    steps it, and counts its calls (one per ``out_time_us`` line the reader hands to a live
    callback), so the fake can wait until a line is handled before it writes the next."""

    def __init__(self) -> None:
        self.now, self.calls, self.stuck = 1000.0, 0, ""
        self.cond = threading.Condition()

    def monotonic(self) -> float:
        with self.cond:
            self.calls += 1
            self.cond.notify_all()
            return self.now

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)

    def handled(self, n: int, timeout: float = 30) -> None:
        with self.cond:
            if not self.cond.wait_for(lambda: self.calls >= n, timeout):
                self.stuck = f"the progress reader handled {self.calls} of {n} lines in {timeout} s"
                raise AssertionError(self.stuck)


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    """``render.run`` writing ``-progress`` lines (``ticks`` updates). With ``opts["clock"]``
    (a :class:`_Clock`, installed as ``render.time``) each update steps the clock by
    ``spacing`` s, followed by a half-step update at the same time; each line is handled by
    the reader before the next is written. Without it the lines are written at once."""
    calls: list[list[str]] = []
    opts = {"ticks": 8, "spacing": 0.12, "clock": None}

    def run(args, cwd=None):
        calls.append(args)
        if "-progress" in args:
            dur = float(args[args.index("-t", args.index("-map")) + 1])
            clock, ticks, lines = opts["clock"], opts["ticks"], 0
            with Path(args[args.index("-progress") + 1]).open("a", encoding="utf-8") as fh:

                def write(step: float) -> None:
                    nonlocal lines
                    fh.write(f"out_time_us={int(dur * 1e6 * step / ticks)}\n")
                    fh.write("progress=continue\n")
                    fh.flush()
                    if clock is not None:
                        lines += 1
                        clock.handled(lines)

                for i in range(1, ticks + 1):
                    if clock is not None:
                        clock.now += opts["spacing"]
                    write(i)
                    if clock is not None and i < ticks:
                        write(i + 0.5)  # no time passed since the last call: held back
                fh.write("progress=end\n")
        Path(args[-1]).write_bytes(b"x")
        return ""

    monkeypatch.setattr(R, "run", run)
    monkeypatch.setattr(R, "probe", lambda p: media_info(duration=1.0))
    return calls, opts


def _render(clip, tmp_path, progress):
    src = P.RenderSource("sdk", ("in.mp4",), "equirect", True, False, "test")
    path = {"keys": [{"t": 0.0, "yaw": 0.0, "pitch": 0.0, "fov": 90.0}]}
    return R.render_segment(
        clip, path, 3.0, 4.0, tmp_path / "p.mp4", src=src, work_dir=tmp_path, progress=progress
    )


def test_progress_rises_to_one_and_stops(fake_ffmpeg, tmp_path, monkeypatch) -> None:
    calls, opts = fake_ffmpeg
    clock = opts["clock"] = _Clock()
    monkeypatch.setattr(R, "time", clock)
    monkeypatch.setattr(R, "PROGRESS_POLL_S", 0.01)  # the reader's poll: only for speed
    scratch = tmp_path / "scratch"  # a private temp dir: a parallel run must not leak into the glob
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    clip = helpers.x3clip(lrv="x.lrv", fps=30.0, frames=300, duration=10.0)
    seen: list[tuple[float, float]] = []
    _render(clip, tmp_path, lambda f: seen.append((f, clock.now)))
    assert not clock.stuck, clock.stuck
    n = len(seen)
    vals = [v for v, _ in seen]
    ticks = opts["ticks"]
    # each update once, capped below 1.0 until done(); the half-steps came too soon after one
    want = [i / ticks for i in range(1, ticks)] + [0.999, 1.0]
    assert vals == pytest.approx(want), vals
    gaps = np.diff([t for _, t in seen[:-1]])
    assert (gaps >= R.PROGRESS_MIN_S).all(), gaps
    # nothing after the return: the reader thread, the only other caller, is joined
    assert not [t for t in threading.enumerate() if t.name == "pano-render-progress"]
    assert len(seen) == n
    progress_file = Path(calls[0][calls[0].index("-progress") + 1])
    # the file was made in the private dir, so the glob below really checks cleanup
    assert progress_file.parent == scratch
    assert not list(scratch.glob("cutpoint-pro*"))


def test_a_raising_callback_does_not_break_the_render(fake_ffmpeg, tmp_path, caplog) -> None:
    clip = helpers.x3clip(lrv="x.lrv", fps=30.0, frames=300, duration=10.0)
    seen: list[float] = []

    def bad(f):
        seen.append(f)
        raise RuntimeError("UI gone")

    with caplog.at_level(logging.DEBUG, logger="cutpoint.pano.render"):
        rec = _render(clip, tmp_path, bad)
    assert (tmp_path / "p.mp4").is_file() and rec["read_error"] is None
    assert len(seen) == 1
    assert [r.levelname for r in caplog.records if "progress callback" in r.message] == ["DEBUG"]


def test_a_locked_progress_file_does_not_fail_the_render(fake_ffmpeg, tmp_path, monkeypatch):
    real = Path.unlink
    locked: list[Path] = []

    def unlink(self, missing_ok=False):
        if self.name.startswith("cutpoint-progress-"):
            locked.append(self)
            raise PermissionError(13, "The process cannot access the file", str(self))
        return real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    clip = helpers.x3clip(lrv="x.lrv", fps=30.0, frames=300, duration=10.0)
    seen: list[float] = []
    rec = _render(clip, tmp_path, seen.append)
    assert locked and rec["read_error"] is None and seen[-1] == 1.0
    assert (tmp_path / "p.mp4").is_file()
    for f in locked:
        real(f, missing_ok=True)


def test_no_progress_keeps_the_command(fake_ffmpeg, tmp_path) -> None:
    calls, _ = fake_ffmpeg
    clip = helpers.x3clip(lrv="x.lrv", fps=30.0, frames=300, duration=10.0)
    _render(clip, tmp_path, None)
    _render(clip, tmp_path, lambda f: None)
    assert "-progress" not in calls[0]
    with_p = calls[1]
    i = with_p.index("-progress")
    assert with_p[:i] + with_p[i + 3 :] == calls[0]  # only -progress FILE -nostats added


# --------------------------------------------------------------------------- level_forward
@pytest.fixture
def pano_project(home, tmp_path, monkeypatch):
    """A 360 project with one reachable 24 s clip (and its IMU file), no view layer and a
    stubbed orientation track."""
    cam = tmp_path / "cam"
    cam.mkdir()
    lrv = cam / helpers.LRV
    lrv.write_bytes(b"x")
    (cam / helpers.INSV[0]).write_bytes(b"x")
    clip = helpers.x3clip(lrv=str(lrv), frames=720, duration=24.0)
    proj = tmp_path / "proj"
    proj.mkdir()
    cache.save_json(proj / "pano.json", {"clips": [clip.to_json()]})
    monkeypatch.setattr(G, "orientation", lambda *a, **k: helpers.orientation(n=900))
    return proj, clip


def _plan_fails(monkeypatch, err: Exception) -> None:
    def fail(*a, **k):
        raise err

    monkeypatch.setattr(D, "compute_path", fail)


def test_footage_offline_only_for_the_source_itself(pano_project, monkeypatch) -> None:
    proj, clip = pano_project
    model = Path("models") / "clip-vit.bin"
    cases = [
        (
            FileNotFoundError(2, "No such file or directory", str(model)),
            "missing file: clip-vit.bin",
        ),
        (
            PermissionError(13, "Permission denied", str(model)),
            "director could not plan (PermissionError: Permission denied, clip-vit.bin)",
        ),
        (OSError("disk on fire"), "director could not plan (OSError: disk on fire)"),
        # the source is there but cannot be opened: still the footage
        (
            PermissionError(13, "Permission denied", clip.source),
            "footage offline (Permission denied)",
        ),
    ]
    for err, want in cases:
        _plan_fails(monkeypatch, err)
        got = C.preview_path(proj, clip.source, 4.0, 12.5)
        assert got["kind"] == "level_forward" and got["reason"] == want
        assert got["path"]["level"] == "imu"

    # the source cannot be stat-ed: footage offline, whatever the error names
    cam = Path(clip.source).parent
    cam.rename(cam.with_name("cam-offline"))
    try:
        _plan_fails(monkeypatch, FileNotFoundError(2, "No such file or directory", str(model)))
        got = C.preview_path(proj, clip.source, 4.0, 12.5)
    finally:
        cam.with_name("cam-offline").rename(cam)
    assert got["reason"] == "footage offline (No such file or directory)"


def test_footage_offline_through_source_remap(pano_project, monkeypatch, home, tmp_path) -> None:
    proj, clip = pano_project
    cam = Path(clip.source).parent
    alt = tmp_path / "alt"
    alt.mkdir()
    for f in cam.iterdir():
        (alt / f.name).write_bytes(b"x")
    remap(home, monkeypatch, cam, alt)
    remapped = config.remap_source(clip.source)
    assert remapped != Path(clip.source)
    # the error names the remapped path, not the source as given: still the footage
    _plan_fails(monkeypatch, PermissionError(13, "Permission denied", str(remapped)))
    got = C.preview_path(proj, clip.source, 4.0, 12.5)
    assert got["kind"] == "level_forward"
    assert got["reason"] == "footage offline (Permission denied)"


def test_level_forward_records_an_upright_forward_axis(pano_project, monkeypatch) -> None:
    proj, clip = pano_project
    _plan_fails(monkeypatch, KeyError("x"))
    assert "forward_axis" not in C.preview_path(proj, clip.source, 4.0, 12.5)["path"]
    o = helpers.orientation(n=900)
    upright = G.Orientation(o.t, np.tile([0.0, -1.0, 0.0], (900, 1)), o.heading, o.heading, o.meta)
    monkeypatch.setattr(G, "orientation", lambda *a, **k: upright)
    got = C.preview_path(proj, clip.source, 4.0, 12.5)
    assert got["kind"] == "level_forward" and got["path"]["forward_axis"] == "+z"


def test_level_forward_has_the_director_margin(pano_project, monkeypatch) -> None:
    proj, clip = pano_project
    _plan_fails(monkeypatch, KeyError("x"))
    assert D.planned_span(clip, 12.0, 13.0) == (12.0 - D.PATH_MARGIN_S, 13.0 + D.PATH_MARGIN_S)
    for (start, end), (t0, t1) in {
        (12.0, 13.0): (2.0, 23.0),  # the full margin on both sides
        (4.0, 12.5): (0.0, 22.5),  # cut at the clip's start
        (15.0, 20.0): (5.0, 24.0),  # ... and at its end
    }.items():
        path = C.preview_path(proj, clip.source, start, end)["path"]
        assert path["segment"] == {"start": start, "end": end}
        assert path["planned"] == {"start": t0, "end": t1} and (t0, t1) == D.planned_span(
            clip, start, end
        )
        assert [k["t"] for k in path["keys"]] == [t0, t1]
        assert path["seconds_by_target"] == {"forward": round(t1 - t0, 1)}


# --------------------------------------------------------------------------- preview_key
def test_preview_key_is_stable_and_covers_what_changes_pixels(monkeypatch) -> None:
    path = {"keys": [{"t": 0.0, "yaw": 10.0, "pitch": -5.0, "fov": 90.0}], "level": "imu"}
    fmt = R.Format360(640, 360)
    settings = {"imu_offset_s": 0.1, "level_strength": 0.7}

    def key(p=path, vertical=False, f=fmt, s=settings) -> str:
        return C.preview_key(p, vertical=vertical, fmt=f, settings=s)

    base = key()
    assert len(base) == 16 and int(base, 16) >= 0
    assert base == key(json.loads(json.dumps(path)), s=dict(reversed(settings.items())))
    assert base == "32d830e78ac9a891"  # the same on every run and OS (no hash())

    changed = {
        "path": key(p=path | {"level": R.UPRIGHT}),
        "vertical": key(vertical=True),
        "width": key(f=R.Format360(641, 360)),
        "height": key(f=R.Format360(640, 361)),
        "fps": key(f=R.Format360(640, 360, 25)),
    }
    for k in C.PREVIEW_SETTINGS:
        changed[k] = key(s=settings | {k: 0.33})
    assert {"imu_offset_s", "level_strength", "tilt_follow_s", "max_follow_deg"} <= set(changed)
    assert base not in changed.values() and len(set(changed.values())) == len(changed)
    for unrelated in (
        {"equirect_yaw_offset": 90.0},
        {"cmd_every": 4},
        {"director": {"fov_wide": 100.0}},
        {"auto_stitch": False},
    ):
        assert key(s=settings | unrelated) == base, unrelated
    monkeypatch.setattr(C, "PREVIEW_VERSION", C.PREVIEW_VERSION + 1)
    assert key() != base


def test_preview_key_keeps_the_whole_rate_and_names_a_fractional_one() -> None:
    """#2186: a 30 fps key is the one cached previews were made under (the literal is origin/main's,
    as pinned above); 29.97 is not cut to 29 and 59.94 differs from both."""
    path = {"keys": [{"t": 0.0, "yaw": 10.0, "pitch": -5.0, "fov": 90.0}], "level": "imu"}
    settings = {"imu_offset_s": 0.1, "level_strength": 0.7}

    def key(fps) -> str:
        return C.preview_key(
            path, vertical=False, fmt=R.Format360(640, 360, fps), settings=settings
        )

    assert key(30) == key(Fraction(30)) == "32d830e78ac9a891"
    keys = [key(Fraction(30000, 1001)), key(Fraction(60000, 1001)), key(30), key(60)]
    assert len(set(keys)) == 4
    # not cut to a whole number: with ``int(fmt.fps)`` these pairs had one key
    assert key(Fraction(30000, 1001)) != key(29)
    assert key(Fraction(60000, 1001)) != key(59)


# --------------------------------------------------------------------------- real ffmpeg
@pytest.mark.slow
@needs_ffmpeg
def test_level_forward_preview_renders_a_synthetic_dfisheye(home, tmp_path) -> None:
    """End to end without IMU or layers: preview_path falls back to an upright forward view,
    and render_segment renders it from a dual fisheye with real ffmpeg progress."""
    cam = tmp_path / "cam"
    cam.mkdir()
    src = cam / "fisheye.mp4"  # not an X3 name: no _00_.insv, no IMU
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=size=640x320:rate=30:duration=3", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=3", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)],
        check=True,
    )  # fmt: skip
    clip = helpers.x3clip(
        lrv=str(src), insv=[str(src)], mode="4k", fps=30.0, frames=90, duration=3.0
    )
    proj = tmp_path / "proj"
    proj.mkdir()
    cache.save_json(proj / "pano.json", {"clips": [clip.to_json()]})
    got = C.preview_path(proj, src, 0.5, 2.5)
    assert got["kind"] == "level_forward" and got["path"]["level"] == R.UPRIGHT
    seen: list[float] = []
    out = tmp_path / "preview.mp4"
    rec = R.render_segment(
        clip,
        got["path"],
        0.5,
        2.5,
        out,
        fmt=R.Format360(320, 180),
        src=P.RenderSource("dfisheye", (str(src),), "dfisheye", False, True, "test"),
        work_dir=tmp_path / "work",
        progress=seen.append,
    )
    info = probe(out)
    assert (info.width, info.height) == (320, 180) and info.duration == pytest.approx(2.0, abs=0.2)
    assert rec["read_error"] is None and rec["commands"] == 0  # a still view
    assert seen and seen == sorted(seen) and seen[-1] == 1.0 and seen.count(1.0) == 1
