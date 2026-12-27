"""360 render sources (FlowState sidecar -> ``levelled``) and ``v360`` command composition.

No ffmpeg or footage: ``render.run`` / ``render.probe`` are monkeypatched and the
IMU orientation is synthetic.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from conftest import media_info, write
from cutpoint import encode, ffmpeg_utils, paths
from cutpoint.errors import FFmpegError
from cutpoint.insta360 import imu_source
from cutpoint.pano import geometry as G
from cutpoint.pano import project, qa, render, x3
from cutpoint.pano.x3 import X3Clip
from pano_helpers import (
    LRV,
    SKY_MOUNT,
    fuse_rotations,
    qmul,
    quat,
    rot,
    rotations_imu,
    turning,
    x3clip,
)

FPS = 30.0
CHECK = render.hstack_cuts_last_frame  # the real one: the fixture below replaces it


@pytest.fixture
def clip() -> X3Clip:
    return x3clip(lrv=LRV, fps=FPS, frames=300, duration=10.0)


@pytest.fixture(autouse=True)
def fresh_warnings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(project, "_flowstate_warned", set())
    # the commands asserted below are the CPU ones, whatever GPU this machine has
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(render, "gpu_pass_for", lambda _path: None)
    monkeypatch.setattr(render, "hstack_cuts_last_frame", lambda: False)  # nor its ffmpeg


def _stitched(tmp_path: Path) -> Path:
    d = tmp_path / "stitched"
    d.mkdir(exist_ok=True)
    cfg = paths.config_file()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps({"pano": {"stitched_dir": str(d)}}), encoding="utf-8")
    return d


# --------------------------------------------------------------------------- resolve_source
class TestResolveSource:
    def _sdk_file(self, tmp_path: Path, clip: X3Clip, args: list[str] | None) -> Path:
        _stitched(tmp_path)
        out = project.sdk_output(clip)
        out.write_bytes(b"x")
        if args is not None:
            meta = {"version": 1, "stitch_args": args, "sdk_version": "3.1.5"}
            project.equirect_sidecar(out).write_text(json.dumps(meta), encoding="utf-8")
        return out

    def test_sidecar_without_flowstate_is_not_levelled(self, tmp_path, clip, caplog):
        self._sdk_file(tmp_path, clip, ["-stitch_type", "optflow", "-enable_stitchfusion"])
        with caplog.at_level(logging.WARNING):
            src = project.resolve_source(clip, "sdk")
        assert (src.mode, src.projection, src.levelled) == ("sdk", "equirect", False)
        assert caplog.text == ""

    def test_sidecar_with_flowstate_is_levelled_with_warning(self, tmp_path, clip, caplog):
        self._sdk_file(tmp_path, clip, ["-enable_flowstate", "-enable_stitchfusion"])
        with caplog.at_level(logging.WARNING):
            src = project.resolve_source(clip, "auto")
        assert (src.mode, src.levelled) == ("sdk", True)
        assert "stitched with FlowState" in caplog.text
        assert "cutpoint 360 stitch <project> --clips 001 --force" in caplog.text

    def test_missing_sidecar_is_treated_as_flowstate(self, tmp_path, clip, caplog):
        out = self._sdk_file(tmp_path, clip, None)
        with caplog.at_level(logging.WARNING):
            src = project.resolve_source(clip, "sdk")
            project.resolve_source(clip, "sdk")
        assert src.levelled is True
        assert f"no sidecar {project.equirect_sidecar(out).name}" in caplog.text
        assert "--force" in caplog.text
        assert caplog.text.count("no sidecar") == 1  # once per file

    def test_studio_is_levelled_with_warning(self, tmp_path, clip, caplog, monkeypatch):
        export = tmp_path / "export_001.mp4"
        monkeypatch.setattr(project, "find_studio_export", lambda c: (export, "Studio export"))
        with caplog.at_level(logging.WARNING):
            src = project.resolve_source(clip, "studio")
        assert (src.mode, src.projection, src.levelled) == ("studio", "equirect", True)
        assert "Studio export, assumed FlowState" in caplog.text


# --------------------------------------------------------------------------- command_lines
def _path(*keys: tuple[float, float, float]) -> dict:
    return {"keys": [{"t": t, "yaw": y, "pitch": p, "fov": 90.0} for t, y, p in keys]}


def _src(projection: str, levelled: bool) -> project.RenderSource:
    return project.RenderSource("sdk", ("in.mp4",), projection, levelled, False, "test")


def _sound_graph(args: list[str]) -> str:
    """The audio graph of a render's command: the second ``-filter_complex`` (#2057)."""
    return args[args.index("-filter_complex", args.index("-filter_complex") + 1) + 1]


def _init_matrix(init: dict) -> np.ndarray:
    return G.rot_r(init["roll"]) @ G.rot_y(init["yaw"]) @ G.rot_p(init["pitch"])


def _replay(init: dict, lines: list[str]) -> np.ndarray:
    """The rotation v360 ends up with after the incremental sendcmd lines."""
    cur = _init_matrix(init)
    axes = {"roll": G.rot_r, "yaw": G.rot_y, "pitch": G.rot_p}
    for line in lines:
        for part in line.split(" ", 1)[1].rstrip(";").split(", "):
            _, name, val = part.split()
            if name in axes:
                cur = cur @ axes[name](float(val))
    return cur


class TestCommandLines:
    FMT = render.Format360(640, 360)

    def test_known_case_forward_ray(self, clip):
        """Sky lens straight up: R_VW = Rp(90), so the view centre samples C @ FORWARD_V."""
        orient = turning(300, FPS)
        assert np.allclose(render.stabilised_r_vw(orient, np.arange(30, 45), 0.7, 0.5), G.rot_p(90))
        path = _path((0.0, 0.0, 0.0), (10.0, 0.0, 0.0))
        _, init = render.command_lines(
            clip, path, _src("equirect", False), 1.0, 0.5, self.FMT, 2, orient
        )
        centre = _init_matrix(init) @ np.array([0.0, 0.0, 1.0])
        assert np.allclose(centre, G.SDK_EQUIRECT_FROM_CAMERA @ G.FORWARD_V, atol=1e-4)

    def test_equirect_is_constant_rotation_of_dfisheye(self, clip):
        orient = turning(300, FPS, np.linspace(0, 40, 300) ** 1.5 / 40**0.5)  # turning, speeding up
        path = _path((0.0, -30.0, -5.0), (10.0, 60.0, 10.0))
        c = G.SDK_EQUIRECT_FROM_CAMERA
        fish_lines, fish_init = render.command_lines(
            clip, path, _src("dfisheye", False), 2.0, 3.0, self.FMT, 2, orient
        )
        eq_lines, eq_init = render.command_lines(
            clip, path, _src("equirect", False), 2.0, 3.0, self.FMT, 2, orient
        )
        assert np.allclose(_init_matrix(eq_init), c @ _init_matrix(fish_init), atol=1e-4)
        # after all incremental commands both reach the same target, up to C
        assert eq_lines and fish_lines
        got = _replay(eq_init, eq_lines)
        assert np.allclose(got, c @ _replay(fish_init, fish_lines), atol=3e-3)
        # ... which is C @ R_VW @ view of the frame the last command is for
        j = round((2.0 + float(eq_lines[-1].split()[0]) + render.CMD_LEAD_S) * FPS)
        yaw, pitch, _ = render.D.evaluate(path, np.array([j / FPS]))
        r_vw = render.stabilised_r_vw(orient, np.arange(60, j + 1), 0.7, 0.5)[-1]
        target = c @ r_vw @ G.view_matrix(float(yaw[0]), float(pitch[0]))
        assert np.allclose(got, target, atol=3e-3)

    def test_commands_lead_their_frames_after_a_seek(self, clip):
        """After ``-ss`` the first frame is source frame ceil(start * fps): every
        command lands just before its own frame's timestamp, one per frame."""
        clip = dataclasses.replace(clip, fps=30000 / 1001)
        path = _path((0.0, 0.0, 0.0), (10.0, 90.0, 0.0))
        start = 1.01
        lines, _ = render.command_lines(
            clip, path, _src("equirect", True), start, 1.0, self.FMT, 1, None
        )
        times = np.array([float(ln.split()[0]) for ln in lines])
        pts = (math.ceil(start * clip.fps) + 1 + np.arange(len(times))) / clip.fps - start
        assert pts[0] - 1 / clip.fps == pytest.approx(0.0244, abs=1e-4)  # frame 31, not 0
        assert np.allclose(pts - times, render.CMD_LEAD_S, atol=1e-4)
        assert len(times) >= 30  # covers the whole second

    def test_level_strength_locks_or_follows_tilt(self):
        """Camera rolling +-10 deg about the travel direction: a full lock keeps the
        display up vertical, 0 follows the camera's (smoothed) roll."""
        n = 240
        roll = 10 * np.sin(2 * np.pi * np.arange(n) / FPS / 4)
        q = np.array([qmul(quat((0, 0, 1), r), SKY_MOUNT) for r in roll])
        orient = dataclasses.replace(turning(n, FPS), q=q)
        idx = np.arange(n)

        def display_tilt(strength: float) -> np.ndarray:
            r_vw = render.stabilised_r_vw(orient, idx, strength, 0.5)
            up = np.einsum("kij,kjl,l->ki", orient.cam_to_world(idx), r_vw, [0.0, -1.0, 0.0])
            return np.degrees(np.arccos(np.clip(-up[:, 1], -1, 1)))

        assert display_tilt(1.0).max() < 0.01
        assert 5 < display_tilt(0.0).max() < 10.5
        assert display_tilt(0.7).max() == pytest.approx(0.3 * display_tilt(0.0).max(), rel=0.05)

    @staticmethod
    def _rolled(roll_deg: np.ndarray) -> G.Orientation:
        """Camera on the usual mount, rolled by ``roll_deg`` about the travel direction."""
        q = np.array([qmul(quat((0, 0, 1), r), SKY_MOUNT) for r in roll_deg])
        return dataclasses.replace(turning(len(roll_deg), FPS), q=q)

    @staticmethod
    def _display_tilt(orient: G.Orientation, idx: np.ndarray, *args: float) -> np.ndarray:
        r_vw = render.stabilised_r_vw(orient, idx, *args)
        up = np.einsum("kij,kjl,l->ki", orient.cam_to_world(idx), r_vw, [0.0, -1.0, 0.0])
        return np.degrees(np.arccos(np.clip(-up[:, 1], -1, 1)))

    def _flip(self) -> G.Orientation:
        """10 s: level, then a 120 deg roll over 0.5 s at 5 s (a fall), held."""
        t = np.arange(300) / FPS
        return self._rolled(120 * np.clip((t - 5.0) / 0.5, 0.0, 1.0))

    def test_flip_shows_at_most_the_capped_follow(self):
        """#442: a re-orientation of 100+ deg in a clip showed 30 % of it (~20 deg of
        tilt); capped at max_follow_deg 30 the view leans at most 9 deg."""
        orient, idx = self._flip(), np.arange(300)
        uncapped = self._display_tilt(orient, idx, 0.7, 0.5, 180.0)
        assert np.percentile(uncapped, 95) > 12  # the bug: over the QA cap
        tilt = self._display_tilt(orient, idx, 0.7, 0.5)  # defaults
        assert np.percentile(tilt, 95) <= 12
        assert tilt.max() <= 0.3 * render.MAX_FOLLOW_DEG + 0.01

    def test_upside_down_is_still_capped(self):
        """The followed up exactly opposite the vertical (the last third turned over,
        no smoothing): no great circle is defined, the cap still applies."""
        orient, idx = self._rolled(np.r_[np.zeros(200), np.full(100, 180.0)]), np.arange(300)
        tilt = self._display_tilt(orient, idx, 0.7, 0.0)
        assert tilt.max() <= 0.3 * render.MAX_FOLLOW_DEG + 0.01

    def test_an_exact_flip_over_the_span_gives_a_rotation(self):
        """An exact 180-degree flip over the span made the mean up zero and the rotation NaN:
        half the frames level, half turned 180 deg about the camera z axis."""
        n = 120
        q = np.r_[
            np.tile([1.0, 0.0, 0.0, 0.0], (n // 2, 1)), np.tile([0.0, 0.0, 0.0, 1.0], (n // 2, 1))
        ]
        up = np.einsum("kji,j->ki", G.quat_matrix(q), [0.0, -1.0, 0.0])  # world up, camera axes
        o = G.Orientation(
            t=np.arange(n) / FPS, up=up, heading=np.zeros(n), heading_smooth=np.zeros(n),
            meta={"fps": FPS}, q=q,
        )  # fmt: skip
        r_vw = render.stabilised_r_vw(o, np.arange(n), 0.7, 0.5)
        assert np.isfinite(r_vw).all()
        assert np.allclose(np.einsum("kji,kjl->kil", r_vw, r_vw), np.eye(3), atol=1e-9)

    def test_steady_lean_under_the_cap_is_unchanged(self):
        """Leans under max_follow_deg from the clip's mean attitude follow as before:
        a constant 25 deg mount tilt plus a slow +-20 deg sway."""
        n = 300
        sway = 20 * np.sin(2 * np.pi * np.arange(n) / FPS / 5)
        orient, idx = self._rolled(25 + sway), np.arange(n)
        capped = render.stabilised_r_vw(orient, idx, 0.7, 0.5)
        free = render.stabilised_r_vw(orient, idx, 0.7, 0.5, 180.0)
        assert np.allclose(capped, free, atol=1e-9)
        assert self._display_tilt(orient, idx, 0.7, 0.5).max() > 3  # it does follow

    def test_max_follow_deg_from_config(self, clip, monkeypatch):
        """``pano.max_follow_deg`` reaches the renderer and the QA model (default 30)."""
        seen: list[float] = []
        real = render.stabilised_r_vw

        def spy(orient, idx, strength, follow_s, max_follow=render.MAX_FOLLOW_DEG):
            seen.append(max_follow)
            return real(orient, idx, strength, follow_s, max_follow)

        monkeypatch.setattr(render, "stabilised_r_vw", spy)
        path = _path((0.0, 0.0, 0.0), (10.0, 0.0, 0.0))
        orient = self._flip()

        def both() -> None:
            render.command_lines(clip, path, _src("equirect", False), 1.0, 0.5, self.FMT, 1, orient)
            qa.horizon_roll(orient, path, np.arange(1.0, 1.5, 0.1))

        both()
        cfg = paths.config_file()
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps({"pano": {"max_follow_deg": 45}}), encoding="utf-8")
        both()
        assert seen == [30.0, 30.0, 45.0, 45.0]

    def test_the_qa_model_is_the_renderers_rotation_model(self, clip):
        """A366: command_lines and the QA's model (horizon_roll, render_rotations without
        commands) share model_rotations: at a time between frames both use the frame the
        render shows after a seek (ceil), not the nearest one."""
        orient = turning(300, FPS, np.linspace(0, 40, 300) ** 1.5 / 40**0.5)  # turning
        path = _path((0.0, -30.0, -5.0), (10.0, 60.0, 10.0))
        start = 2.01  # 60.3 frames: the render shows frame 61 first, round() would say 60
        rot, fov = render.model_rotations(path, orient, np.array([61]), FPS)
        _, init = render.command_lines(
            clip, path, _src("dfisheye", False), start, 1.0, self.FMT, 1, orient
        )
        assert np.allclose(_init_matrix(init), rot[0], atol=1e-4)
        item = {"path": path, "commands": None}
        qa_rot, qa_fov = qa.render_rotations(item, orient, np.array([start]))
        assert np.allclose(qa_rot, rot) and np.array_equal(qa_fov, fov)  # one shown frame
        nearest, _ = render.model_rotations(path, orient, np.array([60]), FPS)
        assert not np.allclose(rot, nearest, atol=1e-4)  # the frame matters here
        up = orient.cam_to_world(np.array([61]))[0].T @ [0.0, -1.0, 0.0]
        u = rot[0].T @ up
        want = math.degrees(math.atan2(u[0], -u[1]))
        assert qa.horizon_roll(orient, path, np.array([start]))[0] == pytest.approx(want)
        # a levelled source: the plain view with the equirect yaw offset, no IMU
        lv, _ = render.model_rotations(path, None, np.array([61]), FPS, yaw_offset=15.0)
        yaw, pitch, _ = render.D.evaluate(path, np.array([61 / FPS]))
        assert np.allclose(lv[0], G.view_matrix(float(yaw[0]) + 15.0, float(pitch[0])))

    def test_levelled_equirect_uses_path_angles_only(self, clip):
        path = _path((0.0, 25.0, -5.0), (10.0, 25.0, -5.0))
        lines, init = render.command_lines(
            clip, path, _src("equirect", True), 1.0, 1.0, self.FMT, 2, None
        )
        assert lines == []  # still path: nothing to send
        assert np.allclose(_init_matrix(init), G.view_matrix(25.0, -5.0), atol=1e-4)


# --------------------------------------------------------------------------- render_segment
@pytest.fixture
def ffmpeg(monkeypatch):
    calls: list[list[str]] = []

    def run(args, cwd=None):
        calls.append(args)
        Path(args[-1]).write_bytes(b"x")  # the output, which render_segment then renames
        return ""

    monkeypatch.setattr(render, "run", run)
    monkeypatch.setattr(render, "probe", lambda p: media_info(duration=1.0))
    return calls


class TestRenderSegmentSendcmd:
    def _filter(self, args: list[str]) -> str:
        return args[args.index("-filter_complex") + 1]

    def test_still_path_skips_sendcmd(self, clip, tmp_path, ffmpeg):
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        out = tmp_path / "still.mp4"
        rec = render.render_segment(
            clip, path, 3.0, 4.0, out, src=_src("equirect", True), work_dir=tmp_path
        )
        vf = self._filter(ffmpeg[0])
        assert "sendcmd" not in vf
        assert "v360@cam=input=equirect" in vf and ":yaw=10.000:" in vf
        assert rec["commands"] == 0 and rec["cmd_file"] is None
        assert not list(tmp_path.glob("*.cmd"))

    def test_moving_path_uses_sendcmd(self, clip, tmp_path, ffmpeg):
        path = _path((0.0, 0.0, -5.0), (10.0, 90.0, -5.0))
        out = tmp_path / "pan.mp4"
        rec = render.render_segment(
            clip, path, 3.0, 4.0, out, src=_src("equirect", True), work_dir=tmp_path
        )
        assert "sendcmd=f=pan.cmd," in self._filter(ffmpeg[0])
        assert rec["commands"] > 0 and rec["cmd_file"] == "pan.cmd"
        assert (tmp_path / "pan.cmd").read_text(encoding="utf-8").strip()

    @pytest.mark.parametrize(("audio_end", "fade_out"), [(None, "st=0.750"), (3.6, "st=0.450")])
    def test_fade_out_ends_with_the_source_audio(
        self, clip, tmp_path, ffmpeg, monkeypatch, audio_end, fade_out
    ):
        """#250: audio ending 0.6 s into a 1 s render fades out by 0.6 s, not after it."""
        info = media_info(duration=1.0, audio_duration=audio_end)
        monkeypatch.setattr(render, "probe", lambda p: info)
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        out = tmp_path / "a.mp4"
        render.render_segment(
            clip, path, 3.0, 4.0, out, src=_src("equirect", True), work_dir=tmp_path
        )
        assert f"afade=t=out:{fade_out}:" in _sound_graph(ffmpeg[0])

    def test_hdr_source_is_tone_mapped_and_tagged_bt709(self, clip, tmp_path, ffmpeg, monkeypatch):
        """#289: the 360 render converts HLG footage to SDR Rec.709 like a flat export."""
        hlg = {"color_transfer": "arib-std-b67", "color_primaries": "bt2020"}
        info = media_info(duration=1.0, **hlg)
        monkeypatch.setattr(render, "probe", lambda p: info)
        monkeypatch.setattr(encode, "ffmpeg_filters", lambda: frozenset({"zscale", "tonemap"}))
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        render.render_segment(
            clip, path, 3.0, 4.0, tmp_path / "h.mp4", src=_src("equirect", True), work_dir=tmp_path
        )
        args = ffmpeg[0]
        assert ",setsar=1,zscale=tin=arib-std-b67:" in self._filter(args)
        assert f"{encode.sdr_filter(info)},format=yuv420p" in self._filter(args)
        assert "m=bt709:r=tv,format=yuv420p" in self._filter(args)
        i = args.index("-color_range")
        assert args[i : i + 8] == ["-color_range", "tv", *encode.BT709_TAGS]

    def test_sdr_source_render_is_unchanged(self, clip, tmp_path, ffmpeg, monkeypatch):
        bt709 = {"color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709"}
        monkeypatch.setattr(render, "probe", lambda p: media_info(duration=1.0, **bt709))
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        render.render_segment(
            clip, path, 3.0, 4.0, tmp_path / "s.mp4", src=_src("equirect", True), work_dir=tmp_path
        )
        args = ffmpeg[0]
        # fps before scale: ffmpeg 7.1 dropped the last frame otherwise (#1899)
        assert (
            "setpts=PTS-STARTPTS,fps=30:round=down,"
            "scale=in_range=pc:out_range=tv,setsar=1,format=yuv420p[v]"
        ) in self._filter(args)
        assert "-color_primaries" not in args and "-colorspace" not in args

    def test_lut_grades_the_render_after_the_bt709_conversion(
        self, clip, tmp_path, ffmpeg, monkeypatch
    ):
        """#290 stage 1: ``--lut`` reaches 360 clips too, where a flat export puts it."""
        monkeypatch.setattr(render, "probe", lambda p: media_info(duration=1.0))
        lut = encode.Lut(tmp_path / "look.cube", 0.5)
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        render.render_segment(
            clip, path, 3.0, 4.0, tmp_path / "g.mp4", src=_src("equirect", True),
            work_dir=tmp_path, grade=lut,
        )  # fmt: skip
        assert f"setsar=1,{encode.TAG_BT709},{lut.filter()},format=yuv420p[v]" in self._filter(
            ffmpeg[0]
        )

    @pytest.mark.parametrize(
        ("tags", "color"),
        [
            ({}, encode.TAG_BT709),
            ({"color_space": "smpte170m"}, "colorspace=all=bt709:iall=smpte170m:"),
        ],
    )
    def test_untagged_or_bt601_source_render_is_bt709(
        self, clip, tmp_path, ffmpeg, monkeypatch, tags, color
    ):
        """#290: untagged HD is only tagged bt709, BT.601 converted, as in a flat export."""
        monkeypatch.setattr(render, "probe", lambda p: media_info(duration=1.0, **tags))
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        render.render_segment(
            clip, path, 3.0, 4.0, tmp_path / "u.mp4", src=_src("equirect", True), work_dir=tmp_path
        )
        args = ffmpeg[0]
        assert f"setsar=1,{color}" in self._filter(args)
        i = args.index("-color_range")
        assert args[i : i + 8] == ["-color_range", "tv", *encode.BT709_TAGS]

    def test_vaapi_decodes_every_input_and_downloads_each_before_the_stack(
        self, clip, tmp_path, ffmpeg, monkeypatch
    ):
        """AMD: both fisheye inputs are VAAPI-decoded, then come down to the CPU separately."""
        va = ffmpeg_utils.HwDecoder("vaapi", "/dev/dri/renderD128")
        monkeypatch.setattr(render, "gpu_pass_for", lambda _path: va)
        src = project.RenderSource("dfisheye", ("a.mp4", "b.mp4"), "dfisheye", True, True, "t")
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        render.render_segment(clip, path, 3.0, 4.0, tmp_path / "v.mp4", src=src, work_dir=tmp_path)
        args = ffmpeg[0]
        assert args.count("-hwaccel_device") == 2  # one per fisheye input, not the audio input
        dl = "hwdownload,format=nv12,format=yuv420p"
        graph = self._filter(args)
        stack = "[d0][d1]hstack=inputs=2:shortest=1,v360"  # ends with either lens file (#1960)
        assert graph.startswith(f"[0:V]{dl}[d0];[1:V]{dl}[d1];{stack}")

    @pytest.mark.parametrize("dec", [None, ffmpeg_utils.HwDecoder("vaapi", "/dev/dri/renderD128")])
    @pytest.mark.parametrize(
        ("cuts", "hold"), [(True, "tpad=stop=1:stop_mode=clone,"), (False, "")]
    )
    def test_the_last_frame_of_two_stacked_lenses_is_held_only_where_hstack_cuts_it(
        self, clip, tmp_path, ffmpeg, monkeypatch, cuts, hold, dec
    ):
        """#1899: with ffmpeg 7.1 the render came out a frame short. With one that keeps the
        frame, the held copy showed when the span ran past the end of the picture."""
        monkeypatch.setattr(render, "hstack_cuts_last_frame", lambda: cuts)
        monkeypatch.setattr(render, "gpu_pass_for", lambda _path: dec)
        src = project.RenderSource("dfisheye", ("a.mp4", "b.mp4"), "dfisheye", True, True, "t")
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        render.render_segment(clip, path, 3.0, 4.0, tmp_path / "d.mp4", src=src, work_dir=tmp_path)
        graph = self._filter(ffmpeg[0])
        assert f"hstack=inputs=2:shortest=1,{hold}v360" in graph

    @pytest.mark.parametrize(("rotation", "vaapi_inputs"), [(0, 2), (90, 0)])
    def test_rotated_inputs_are_not_decoded_on_vaapi(
        self, clip, tmp_path, ffmpeg, monkeypatch, rotation, vaapi_inputs
    ):
        """#1032: VAAPI does not turn a rotated picture upright, so such inputs decode on the CPU."""
        va = ffmpeg_utils.HwDecoder("vaapi", "/dev/dri/renderD128")
        monkeypatch.setattr(ffmpeg_utils, "decoder_for", lambda _path: va)
        monkeypatch.setattr(ffmpeg_utils, "display_rotation", lambda _path: rotation)
        monkeypatch.setattr(render, "gpu_pass_for", ffmpeg_utils.gpu_pass_for)  # the real rule
        src = project.RenderSource("dfisheye", ("a.mp4", "b.mp4"), "dfisheye", True, True, "t")
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        render.render_segment(clip, path, 3.0, 4.0, tmp_path / "v.mp4", src=src, work_dir=tmp_path)
        assert ffmpeg[0].count("-hwaccel_device") == vaapi_inputs


@pytest.mark.parametrize(
    ("frames", "cuts"), [(4, False), (3, True), (2, True), (0, False), (None, False)]
)
def test_hstack_is_checked_by_the_frames_it_gives(monkeypatch, frames, cuts):
    """2 frames of 4 is ffmpeg 5.1 to 7.1, 4 is 9.0.2; a failed check changes nothing."""

    def run(_args, timeout=None):
        if frames is None:
            raise FFmpegError("x")
        return "#sar 0: 1/1\n" + "0, 0, 0, 1, 1536, 0f\n" * frames

    monkeypatch.setattr(render, "run", run)
    assert CHECK.__wrapped__() is cuts


class TestRenderSegmentGuards:
    """The flat-clip export guards in the 360 renderer: silent sources, ``--compress-peaks``,
    edge keyframes, the input's colour range and read errors."""

    def _render(self, clip, tmp_path, name="g.mp4", **kw):
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        return render.render_segment(
            clip, path, 3.0, 4.0, tmp_path / name, src=_src("equirect", True),
            work_dir=tmp_path, **kw,
        )  # fmt: skip

    def test_a_source_without_audio_gets_silence_and_no_audio_map(
        self, clip, tmp_path, ffmpeg, monkeypatch
    ):
        monkeypatch.setattr(
            render, "probe", lambda p: media_info(duration=1.0, audio_streams=0, acodec=None)
        )
        self._render(clip, tmp_path)
        args = ffmpeg[0]
        graph = _sound_graph(args)
        assert "[1:a:0]" not in graph and "[1:a]" in graph
        i = args.index("lavfi")
        assert args[i - 1] == "-f" and args[i + 4] == encode.SILENCE
        assert args.count("-i") == 2  # the equirect and the silence, not the clip's audio

    def test_a_source_with_audio_still_maps_its_first_track(self, clip, tmp_path, ffmpeg):
        self._render(clip, tmp_path)
        args = ffmpeg[0]
        assert "[1:a:0]" in _sound_graph(args)
        assert "lavfi" not in args

    def test_compress_peaks_reaches_the_audio_graph_and_tags_the_clip(self, clip, tmp_path, ffmpeg):
        self._render(clip, tmp_path, peaks=",acompressor=x")
        args = ffmpeg[0]
        graph = _sound_graph(args)
        limiter = encode.limiter_chain(encode.CLIP_LIMIT_DB, encode.has_soxr())
        assert f"{encode.A_FMT},acompressor=x" in graph
        assert limiter in graph and graph.index("acompressor") < graph.index(limiter)
        assert f"comment={encode.PEAK_TAG}" in args

    def test_no_peaks_no_limiter_and_no_tag(self, clip, tmp_path, ffmpeg):
        self._render(clip, tmp_path)
        args = ffmpeg[0]
        assert "acompressor" not in _sound_graph(args)
        assert not any(a.startswith("comment=") for a in args)

    def test_the_clip_gets_the_edge_keyframes_of_a_flat_export(self, clip, tmp_path, ffmpeg):
        self._render(clip, tmp_path)
        args = ffmpeg[0]
        assert "-force_key_frames" in args

    @pytest.mark.parametrize("placed", [False, True], ids=["plain seek", "placed"])
    @pytest.mark.parametrize("empty", [False, True], ids=["with sound", "silence"])
    def test_picture_and_sound_have_graphs_of_their_own(
        self, clip, tmp_path, ffmpeg, monkeypatch, placed, empty
    ):
        """ffmpeg 9.0.2 may never end a render whose picture and sound share a graph (#2057),
        with the sound placed by its timestamps (-copyts) or not; also the silence's."""
        if placed:
            read = ["-copyts", "-ss", "3.000", "-t", "1.000", "-i", LRV]
            monkeypatch.setattr(
                render, "_source_audio", lambda *_a, **_k: (read, "[1:a:0]anull[a]")
            )
            seek = ["-copyts", "-ss", "2.000", "-t", "3.000"]
            window = SimpleNamespace(seek=seek, video="setpts=PTS,")
            monkeypatch.setattr(render, "placed_window", lambda *_a, **_k: window)
        if empty:  # a source with audio, but silence (as after the span had none)
            monkeypatch.setattr(render, "ClipSound", lambda _silent: encode.ClipSound(True))
        self._render(clip, tmp_path)
        args = ffmpeg[0]
        assert args.count("-filter_complex") == 2 and ("-copyts" in args) == placed
        picture, sound = (args[i + 1] for i, a in enumerate(args) if a == "-filter_complex")
        assert picture.endswith("[v]") and ":a" not in picture and "[a]" not in picture
        assert sound.endswith("[a]") and "[v]" not in sound and ":V" not in sound
        assert args[args.index("-map") :][:4] == ["-map", "[v]", "-map", "[a]"]
        assert ("[p0]" in picture) == placed
        # the silence: an input of its own, or beside -copyts a source in the graph (#1968)
        assert ("lavfi" in args) == (empty and not placed)
        assert sound.startswith(
            encode.SILENCE if empty and placed else "[1:a]" if empty else "[1:a:0]"
        )

    @pytest.mark.parametrize(
        ("version", "heard", "stops"),
        [("9.0.2", True, True), ("9.0.2", False, False), ("6.1.1", True, False)],
        ids=["7+ sound may be there", "7+ no sound", "6.1"],
    )
    def test_a_render_written_without_its_sound_is_taken_as_failed_on_ffmpeg_7(
        self, clip, tmp_path, monkeypatch, version, heard, stops
    ):
        """With the sound in a graph of its own, ffmpeg 9.0.2 may exit 0 and write a render
        without its audio stream where the span has no sound (#2057). From 7 on that is taken as
        the failure it replaces, as in a flat export: it stops where the sound may be there, else
        the render is made again with silence; on 6.1 (which leaves an empty stream out) silence.
        Never a clip without an audio stream."""
        silent: list[bool] = []

        def run(args, cwd=None):
            silent.append(encode.SILENCE in args)
            Path(args[-1]).write_bytes(b"x")
            return ""

        def version_run(args, **_kw):
            assert "-version" in args
            return f"ffmpeg version {version} Copyright (c) 2000-2026 the FFmpeg developers"

        monkeypatch.setattr(render, "run", run)
        monkeypatch.setattr(ffmpeg_utils, "run", version_run)
        monkeypatch.setattr(encode, "has_sound", lambda *_a, **_k: heard)
        # the source has its audio; a render has it only with silence
        monkeypatch.setattr(
            render,
            "probe",
            lambda p: media_info(duration=1.0, audio_streams=int(not silent or silent[-1])),
        )
        out = tmp_path / "g.mp4"
        if stops:
            with pytest.raises(FFmpegError, match=encode._EMPTY_STREAM_RE.pattern):
                self._render(clip, tmp_path)
            assert not out.exists()
            assert not list(tmp_path.glob(".g.*part.mp4"))  # folders.part_path, either form
        else:
            self._render(clip, tmp_path)
            assert out.exists()
        assert silent == ([False] if stops else [False, True])

    @pytest.mark.parametrize(
        ("tag", "in_range"),
        [("tv", ""), ("mpeg", ""), ("pc", "in_range=pc:"), (None, "in_range=pc:")],
    )
    def test_the_input_colour_range_is_read_not_assumed(
        self, clip, tmp_path, ffmpeg, monkeypatch, tag, in_range
    ):
        """An X3 original (full range, or untagged) is read as full range; a limited-range
        SDK stitch is not stretched."""
        monkeypatch.setattr(render, "probe", lambda p: media_info(duration=1.0, color_range=tag))
        self._render(clip, tmp_path)
        graph = ffmpeg[0][ffmpeg[0].index("-filter_complex") + 1]
        assert f"fps=30:round=down,scale={in_range}out_range=tv,setsar=1" in graph

    def test_a_complete_render_with_read_errors_is_kept_whole_and_warned(
        self, clip, tmp_path, monkeypatch
    ):
        from cutpoint import jsonout  # noqa: PLC0415

        got: list[tuple[str, list]] = []
        monkeypatch.setattr(jsonout, "warn", lambda code, msg, files=(): got.append((code, files)))
        rec = render._read_error(
            "Input/output error\n", 1.0, 3.0, 4.0, "a.mp4", ["/v/x.insv", "/v/a_00_.insv"]
        )
        assert rec == {"failure_time": None, "messages": ["Input/output error"],
                       "retried": False, "end": 4.0}  # fmt: skip
        assert got and got[0][0] == "read_errors_in_clip"
        assert [str(f) for f in got[0][1]] == ["/v/x.insv", "/v/a_00_.insv"]

    def test_a_clean_complete_render_has_no_read_error(self):
        assert render._read_error("", 1.0, 3.0, 4.0, "a.mp4", ["x.insv"]) is None

    def test_a_short_render_is_trimmed_to_what_was_read(self):
        rec = render._read_error("", 0.5, 3.0, 4.0, "a.mp4", ["x.insv"])
        assert rec["failure_time"] == 3.5 and rec["end"] == 3.5


class TestTiltLowPassPadding:
    def test_the_tilt_low_pass_sees_its_whole_kernel_at_the_segment_edges(self, monkeypatch):
        """Padding by the heading sigma alone cut the (longer) tilt kernel at the ends."""
        n = 8000
        orient = dataclasses.replace(turning(n, FPS), q=np.tile(SKY_MOUNT, (n, 1)))
        seen = []
        real = render.gauss_smooth
        monkeypatch.setattr(
            render,
            "gauss_smooth",
            lambda a, s, **kw: (seen.append((len(a), s)), real(a, s, **kw))[1],
        )
        idx = np.arange(4000, 4030)
        render.stabilised_r_vw(orient, idx, 0.7, 20.0)
        tilt_sigma = 20.0 * FPS
        length = next(ln for ln, s in seen if s == tilt_sigma)
        assert length >= len(idx) + 2 * int(3 * tilt_sigma)


# --------------------------------------------------------------------------- moved footage
def test_render_segment_reads_moved_footage_and_records_the_original_paths(moved, tmp_path, ffmpeg):
    clip, old, new = moved
    calls = ffmpeg
    src = project.RenderSource("studio", (str(old / clip.insv[0]),), "equirect", True, False, "t")
    rec = render.render_segment(
        clip, _path((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)), 3.0, 4.0, tmp_path / "o.mp4", src=src
    )
    read = [calls[0][i + 1] for i, a in enumerate(calls[0]) if a == "-i"]
    assert read == [str(new / Path(clip.insv[0]).name), str(new / Path(clip.lrv).name)]
    assert rec["inputs"] == [clip.insv[0]]  # the project keeps recording the original


def test_imu_source_finds_the_insv_of_moved_footage(moved):
    clip, _old, new = moved
    assert imu_source(clip.insv[1]) == new / Path(clip.insv[0]).name


@pytest.mark.parametrize(
    "folder", ["new", "old"], ids=["old-gone-export-in-new", "both-export-in-old"]
)
def test_find_studio_export_searches_the_original_and_the_remapped_folder(
    moved, folder, monkeypatch
):
    clip, old, new = moved
    monkeypatch.setattr(
        ffmpeg_utils, "probe", lambda p: SimpleNamespace(width=200, height=100, duration=1.0)
    )
    export = write({"new": new, "old": old}[folder] / "export" / "20260101_100000_001.mp4")
    assert project.find_studio_export(clip)[0] == export


def test_a_shared_studio_export_dated_like_two_cameras_goes_to_neither(
    tmp_path, monkeypatch, caplog
):
    """#1106: twin cameras share the stamp; a shared folder's export needs the folder tag."""
    monkeypatch.setattr(
        ffmpeg_utils, "probe", lambda p: SimpleNamespace(width=200, height=100, duration=1.0)
    )
    twins = [
        x3clip(clip_id="029", insv=[str(write(tmp_path / cam / "VID_20260301_101500_00_029.insv"))])
        for cam in ("camA", "camB")
    ]
    x3.assign_ids(twins)
    a, b = twins
    shared = tmp_path / "exports"
    plain = write(shared / "VID_20260301_101500_029.mp4")
    with caplog.at_level(logging.WARNING):
        assert [project.find_studio_export(c, [shared])[0] for c in twins] == [None, None]
    assert "clip 20260301_101500_029_cama: VID_20260301_101500_029.mp4: dated" in caplog.text
    assert "clip 20260301_101500_029_camb: VID_20260301_101500_029.mp4: dated" in caplog.text
    assert "add cama to its name" in caplog.text
    tagged = write(shared / "VID_20260301_101500_029_cama.mp4")
    assert project.find_studio_export(a, [shared])[0] == tagged
    assert project.find_studio_export(b, [shared])[0] is None
    own = write(tmp_path / "camB" / "export" / plain.name)  # in its camera's folder: its own
    assert project.find_studio_export(b, [shared])[0] == own


def _twins(tmp_path, *folders):
    clips = [
        x3clip(clip_id="029", insv=[str(write(tmp_path / f / "VID_20260301_101500_00_029.insv"))])
        for f in folders
    ]
    x3.assign_ids(clips)
    return clips


_PROBE = lambda p: SimpleNamespace(width=200, height=100, duration=1.0)  # noqa: E731


@pytest.mark.parametrize(
    ("name", "owners"),
    [
        ("VID_20260301_101500_cam-a.mp4", {"cam-a"}),
        ("VID_20260301_101500_a.mp4", {"a"}),
        ("VID_20260301_101500_a-cam.mp4", {"a-cam"}),
        ("VID_20260301_101500_x-cam-a-y.mp4", {"cam-a"}),  # holds cam-a and a: the longer
        ("VID_20260301_101500_a_cam-a.mp4", {"cam-a"}),  # both tags as whole parts
        ("VID_20260301_101500_zed.mp4", set()),
    ],
)
def test_a_export_with_a_longer_folder_tag_goes_to_that_camera_only(
    tmp_path, monkeypatch, name, owners
):
    """#1358: tag a is a hyphen part of cam-a and a-cam; the longest matching tag wins."""
    monkeypatch.setattr(ffmpeg_utils, "probe", _PROBE)
    clips = _twins(tmp_path, "a", "cam-a", "a-cam")
    shared = tmp_path / "exports"
    export = write(shared / name)
    found = {c.folder_tag[1:]: project.find_studio_export(c, [shared])[0] for c in clips}
    assert found == {t: (export if t in owners else None) for t in found}


def test_a_longer_tagged_export_in_a_camera_folder_is_not_that_cameras(tmp_path, monkeypatch):
    """The name says whose export it is, also in the folder of the camera with the shorter tag."""
    monkeypatch.setattr(ffmpeg_utils, "probe", _PROBE)
    a, cam_a = _twins(tmp_path, "a", "cam-a")
    export = write(tmp_path / "a" / "export" / "VID_20260301_101500_cam-a.mp4")
    assert project.find_studio_export(a)[0] is None
    assert project.find_studio_export(cam_a, [export.parent])[0] == export


def test_the_longer_tag_wins_after_pano_json_is_saved_and_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(ffmpeg_utils, "probe", _PROBE)
    clips = _twins(tmp_path, "a", "cam-a")
    for c in clips:
        c.lrv = c.insv[0].replace("_00_", "_10_").replace(".insv", ".lrv")
    shared = tmp_path / "exports"
    export = write(shared / "VID_20260301_101500_cam-a.mp4")
    project.save(tmp_path / "proj", clips)
    loaded = sorted(project.load(tmp_path / "proj").values(), key=lambda c: c.folder_tag)
    assert [c.rival_tags for c in loaded] == [["cam-a"], ["a"]]
    assert [project.find_studio_export(c, [shared])[0] for c in loaded] == [None, export]


def test_a_single_camera_ignores_tags_in_export_names(tmp_path, monkeypatch):
    monkeypatch.setattr(ffmpeg_utils, "probe", _PROBE)
    (clip,) = _twins(tmp_path, "a")
    assert clip.rival_tags == []
    export = write(tmp_path / "exports" / "VID_20260301_101500_cam-a.mp4")
    assert project.find_studio_export(clip, [export.parent])[0] == export
    assert "rival_tags" not in clip.to_json()


# --------------------------------------------------------------------------- orientation filter
class TestQuatTrack:
    T = np.arange(0, 30.0, 0.001)  # 1 kHz IMU

    def test_gyro_only_recovers_constant_rate(self):
        """90 deg/s about the camera's up axis for 1 s, no accelerometer pull."""
        t = self.T[:1001]
        a_v = np.tile([0.0, -G.G, 0.0], (len(t), 1))
        w_v = np.tile([0.0, math.radians(90), 0.0], (len(t), 1))
        q = G.quat_track(t, a_v, w_v, gain=0.0)
        assert np.allclose(G.quat_matrix(q[-1:])[0], G.rot_y(90), atol=1e-6)

    def test_accelerometer_keeps_it_level(self):
        """A 2 deg/s gyro bias on a still, tilted camera: the pull holds the up
        estimate on gravity (steady error ~ bias / gain), it would drift 60 deg."""
        tilt = np.array([0.3, -1.0, 0.0]) / np.linalg.norm([0.3, -1.0, 0.0])
        a_v = np.tile(G.G * tilt, (len(self.T), 1))
        w_v = np.tile([math.radians(2.0), 0.0, 0.0], (len(self.T), 1))
        q = G.quat_track(self.T, a_v, w_v, gain=0.6)
        up = G.quat_matrix(q[-1:])[0].T @ [0.0, -1.0, 0.0]
        assert math.degrees(math.acos(up @ tilt)) < 5

    def test_the_view_is_upright_again_right_after_a_fall_the_gyro_cannot_follow(self):
        """#1518: four turns in 0.48 s (3000 deg/s) on a gyro that reads 2000 at most lose 480
        deg of turn: the levelled view stayed 120 deg off and took over ten seconds to come
        back, with the camera upright all along."""
        t = np.arange(0, 20.0, 0.001)
        pitch = np.clip((t - 6.0) * 3000.0, 0.0, 4 * 360.0)
        mount = G.quat_matrix(SKY_MOUNT[None])[0]
        o = fuse_rotations(t, rot(0, pitch) @ mount, FPS, int(19 * FPS), gyro_max=2000.0)
        true_up = np.array([0.0, 0.0, -1.0])  # sky lens up before and after the fall
        idx = np.concatenate([np.arange(30, int(5.9 * FPS)), np.arange(int(6.6 * FPS), 540)])
        for r_vw in (
            render.stabilised_r_vw(o, idx, 1.0, 0.5),
            np.stack([o.r_vw(i / FPS) for i in idx]),  # the director's and the view layer's
        ):
            off = np.degrees(np.arccos(np.clip(-r_vw[:, :, 1] @ true_up, -1, 1)))
            assert off.max() < 5

    def test_full_lock_matches_the_directors_frame(self):
        """Fused turning + 20 deg lean IMU: at level_strength 1 the stabilised display
        frame is the director's ``r_vw`` frame (so planned yaws land the same)."""
        fps, dt = 30.0, 0.001
        t = np.arange(0, 12.0, dt)
        psi = 40 * np.sin(2 * np.pi * t / 6)  # turning
        roll = 20 + 1.5 * np.sin(2 * np.pi * 7 * t)  # lean + shake
        q = np.array(
            [
                qmul(qmul(quat((0, 1, 0), p), quat((0, 0, 1), r)), SKY_MOUNT)
                for p, r in zip(psi, roll, strict=True)
            ]
        )
        o = fuse_rotations(t, G.quat_matrix(q), fps, int(12 * fps) - 1)
        idx = np.arange(60, len(o.t) - 60)
        new = render.stabilised_r_vw(o, idx, 1.0, 0.5)
        old = np.stack([o.r_vw(i / fps) for i in idx])
        cos = (np.trace(np.einsum("kji,kjl->kil", old, new), axis1=1, axis2=2) - 1) / 2
        assert np.degrees(np.arccos(np.clip(cos, -1, 1))).max() < 2.0


class TestImuHole:
    """#1867: samples missing from the IMU stream lose the turn in between, as clipping does."""

    MOUNT = G.quat_matrix(SKY_MOUNT[None])[0]

    @staticmethod
    def _turn(t, start, end, deg):
        x = np.clip((t - start) / (end - start), 0.0, 1.0)
        return deg * x * x * (3 - 2 * x)

    def _camera(self, start, end, deg=117.0, *, walking=False, t0=-5.0, t1=12.0):
        """``(t, rm, push)`` of a camera that pitches by ``deg`` between ``start`` and ``end``
        (s), then stands still or shakes and bounces like one worn while walking."""
        t = np.arange(round(t0 * 1000), round(t1 * 1000)) / 1000.0
        on = np.clip((t - end) / 0.3, 0.0, 1.0) * walking
        step = 2 * np.pi * 1.9 * t
        push = np.stack([1.5 * np.sin(step / 2), 3.5 * np.sin(step), 1.2 * np.cos(step)], 1)
        shake = rot(2, 7 * on * np.sin(step / 2)) @ rot(0, 5 * on * np.sin(step + 1))
        return t, shake @ rot(0, self._turn(t, start, end, deg)) @ self.MOUNT, push * on[:, None]

    @staticmethod
    def _fuse(imu, keep, frames):
        return G.fuse(*(x[keep] for x in imu), FPS, frames)

    @staticmethod
    def _tilt(o, t, rm, idx):
        """Degrees between the true up and the view's, the larger of the renderer's track and
        the director's (and the view layer's), per frame of ``idx``."""
        up = -rm[np.searchsorted(t, idx / FPS - 1e-6), 1]
        views = (
            render.stabilised_r_vw(o, idx, 1.0, 0.5),
            np.stack([o.r_vw(i / FPS) for i in idx]),
        )
        cos = [np.clip((-r[:, :, 1] * up).sum(1), -1, 1) for r in views]
        return np.degrees(np.arccos(cos)).max(0)

    @pytest.mark.parametrize("walking", [False, True])
    @pytest.mark.parametrize(("start", "deg"), [(-1.66, 117), (-1.149, 25)])
    def test_the_view_is_upright_from_the_first_frame_after_a_hole_before_the_video(
        self, start, deg, walking
    ):
        """A hole that ends 1 s before the video, the camera turned by ``deg`` in it: the 0.66 s
        of the issue, and the shortest one seen in a recording."""
        t, rm, push = self._camera(start, -1.0, deg, walking=walking)
        keep = (t <= start) | (t >= -1.0)
        o = self._fuse(rotations_imu(t, rm, push=push), keep, 300)
        assert o.meta["gyro_lost"] == [[start, -1.0]]
        assert self._tilt(o, t, rm, np.arange(300)).max() < 5

    def test_a_hole_in_the_video_leaves_the_frames_around_it_upright(self):
        """The missing turn is spread over the hole: no jump at its first or last frame."""
        t, rm, _ = self._camera(4.0, 4.66)
        o = self._fuse(rotations_imu(t, rm), (t <= 4.0) | (t >= 4.66), 300)
        assert o.meta["gyro_lost"] == [[4.0, 4.66]]
        assert self._tilt(o, t, rm, np.r_[0:121, 140:300]).max() < 5
        step = (o.up[120:141] * o.up[121:142]).sum(1)
        assert np.degrees(np.arccos(np.clip(step, -1, 1))).max() < 10  # 117 deg in 20 frames

    @pytest.mark.parametrize("clipped", [(3.8, 4.0), (4.66, 4.86)])
    def test_a_hole_touching_a_clipped_run_is_one_span(self, clipped):
        t, rm, _ = self._camera(3.8, 4.86)
        t, acc, gyr = rotations_imu(t, rm)
        gyr[(t >= clipped[0]) & (t <= clipped[1]), 1] = 2000.0
        o = self._fuse((t, acc, gyr), (t <= 4.0) | (t >= 4.66), 300)
        assert o.meta["gyro_lost"] == [[min(clipped[0], 4.0), max(clipped[1], 4.66)]]
        assert self._tilt(o, t, rm, np.r_[0:114, 146:300]).max() < 5

    def test_a_hole_at_the_start_of_the_stream(self):
        """One sample, then nothing for 0.66 s."""
        t, rm, _ = self._camera(0.0, 0.66, t0=0.0)
        o = self._fuse(rotations_imu(t, rm), (t <= 0.0) | (t >= 0.66), 300)
        assert o.meta["gyro_lost"] == [[0.0, 0.66]]
        assert self._tilt(o, t, rm, np.arange(20, 300)).max() < 5

    def test_a_hole_with_just_enough_samples_after_it_is_levelled(self):
        """The stream ends 0.21 s after the hole: the re-levelling needs 0.2 s near 1 g."""
        t, rm, _ = self._camera(4.0, 4.66)
        keep = (t <= 4.0) | ((t >= 4.66) & (t <= 4.87))
        o = self._fuse(rotations_imu(t, rm), keep, 146)
        assert o.meta["gyro_lost"] == [[4.0, 4.66]]
        assert self._tilt(o, t, rm, np.r_[0:121, 140:146]).max() < 5

    def test_two_holes_close_together_are_levelled_after_the_second(self):
        """0.1 s between them cannot level anything: up to the second hole the track is the
        one from before #1867 (``BEFORE``), after it the view is upright."""
        t, rm, push = self._moving()
        keep = (t <= 3.0) | ((t >= 3.3) & (t <= 3.4)) | (t >= 3.7)
        o = self._fuse(rotations_imu(t, rm, push=push), keep, 180)
        assert o.meta["gyro_lost"] == [[3.4, 3.7]]
        self._check_before(o, "two holes")
        assert self._tilt(o, t, rm, np.arange(111, 180)).max() < 5

    def test_samples_on_both_sides_of_another_hole_do_not_add_up(self):
        """0.15 s before the second hole and 0.1 s after it: neither hole can be levelled."""
        t, rm, _ = self._camera(4.0, 4.66)
        keep = (t <= 4.0) | ((t >= 4.3) & (t <= 4.45)) | ((t >= 4.75) & (t <= 4.85))
        o = self._fuse(rotations_imu(t, rm), keep, 146)
        assert "gyro_lost" not in o.meta

    @pytest.mark.parametrize("clock_hz", [900, 200])
    def test_repeated_timestamps_do_not_hide_a_hole(self, clock_hz):
        """At 200 Hz most of the 1 kHz samples share their time with the one before."""
        t, rm, _ = self._camera(-1.66, -1.0)
        _, acc, gyr = rotations_imu(t, rm)
        coarse = np.floor(t * clock_hz + 1e-6) / clock_hz
        o = self._fuse((coarse, acc, gyr), (t <= -1.66) | (t >= -1.0), 300)
        assert len(o.meta["gyro_lost"]) == 1
        assert self._tilt(o, t, rm, np.arange(300)).max() < 5

    # fuse() of these streams before #1867: frame -> q, up
    BEFORE: ClassVar = {
        "whole": {
            0: (
                [0.866088779831, -0.499890213399, 0.0, 0.0],
                [0.0, -0.500676230133, -0.865634629957],
            ),
            92: (
                [0.96407324542, -0.263748371726, 0.008258083554, -0.030518485115],
                [0.062077881743, -0.859564760766, -0.507242307627],
            ),
            179: (
                [0.964978442333, -0.256357440897, 0.014394364139, -0.053761237067],
                [0.111568878988, -0.861668966607, -0.495054519451],
            ),
        },
        "clipped": {
            0: (
                [0.866088779831, -0.499890213399, 0.0, 0.0],
                [0.0, -0.500676230133, -0.865634629957],
            ),
            92: (
                [0.396456867814, -0.147033306983, -0.879267844618, 0.219297095332],
                [-0.431852241429, -0.860998819739, 0.268672056567],
            ),
            97: (
                [-0.931069692953, 0.214735474558, 0.291548639203, 0.044691093186],
                [-0.041987409313, -0.903774056344, -0.425945433757],
            ),
            179: (
                [-0.926442860096, 0.228473092252, 0.269267701681, 0.130378594584],
                [0.118529151523, -0.861603192991, -0.493549164792],
            ),
        },
        "50 ms gap": {
            0: (
                [0.866088779831, -0.499890213399, 0.0, 0.0],
                [0.0, -0.500676230133, -0.865634629957],
            ),
            91: (
                [0.960216375728, -0.276421416414, 0.011114669513, -0.038107433054],
                [0.081945399371, -0.840205258254, -0.536041113651],
            ),
            92: (
                [0.965063234358, -0.260315229111, 0.007893371747, -0.028751171542],
                [0.062479979924, -0.858593429706, -0.508835508367],
            ),
            179: (
                [0.965630488666, -0.25414249174, 0.014200481105, -0.052608930676],
                [0.111826836965, -0.861043931207, -0.496082762315],
            ),
        },
        "hole near the end": {
            150: (
                [0.953813838585, -0.293978210704, 0.0181406357, -0.059049896624],
                [0.12302097149, -0.819366376153, -0.559914799057],
            ),
            165: (
                [0.950326206306, -0.286703969165, 0.024735509736, -0.118613195856],
                [-0.064482832753, -0.954789658265, -0.290204536062],
            ),
            177: (
                [0.908359148853, -0.335044627479, 0.051126283542, -0.244979299991],
                [0.069668505766, -0.951160146855, -0.300733560379],
            ),
            179: (
                [0.895289983542, -0.358700246165, 0.059658722579, -0.257353483734],
                [0.098911816387, -0.930018709297, -0.353951483875],
            ),
        },
        "two holes": {
            0: (
                [0.866088779831, -0.499890213399, 0.0, 0.0],
                [0.0, -0.500676230133, -0.865634629957],
            ),
            95: (
                [0.930535351923, -0.365997484341, 0.010407924925, -0.006440137966],
                [0.023965826992, -0.846886374623, -0.531233571619],
            ),
            101: (
                [0.890744539561, -0.452847467417, 0.005378480528, 0.038398026552],
                [-0.06015144988, -0.7590865423, -0.648204770406],
            ),
        },
    }

    @pytest.mark.parametrize("case", ["whole", "clipped", "50 ms gap", "hole near the end"])
    def test_streams_without_a_hole_to_level_after_keep_their_track(self, case):
        """Also one whose hole has only 0.1 s of samples after it."""
        o = G.fuse(*self._unchanged(case), FPS, 180)
        assert o.meta.get("gyro_lost") == ([[3.0, 3.199]] if case == "clipped" else None)
        self._check_before(o, case)

    def _check_before(self, o, case):
        for i, (q, up) in self.BEFORE[case].items():
            assert o.q[i] == pytest.approx(q, abs=1e-9)
            assert o.up[i] == pytest.approx(up, abs=1e-9)

    def _moving(self):
        return self._camera(-1.0, 1.0, 60.0, walking=True, t0=-2.0, t1=7.0)

    def _unchanged(self, case):
        """The samples of a walking camera, all of them or with the damage of ``case``."""
        t, rm, push = self._moving()
        t, acc, gyr = rotations_imu(t, rm, push=push)
        keep = t < np.inf
        if case == "clipped":
            gyr[(t >= 3.0) & (t < 3.2), 1] = 2000.0
        elif case == "50 ms gap":
            keep = (t <= 3.0) | (t >= 3.05)
        elif case == "hole near the end":
            keep = (t <= 5.2) | ((t >= 5.86) & (t <= 5.96))
        return t[keep], acc[keep], gyr[keep]


# --------------------------------------------------------------------------- PanoExporter._source warnings
class TestExporterSourceWarnings:
    def _exporter(self, tmp_path, monkeypatch, available):
        """Exporter whose resolve_source offers only the modes in ``available``."""
        modes = {
            "dfisheye": ("dfisheye", "dfisheye", True),
            "sdk": ("sdk", "equirect", False),
        }

        def fake(clip, prefer="auto"):
            mode = prefer
            if prefer == "auto":
                mode = "sdk" if "sdk" in available else "dfisheye"
            if mode not in available and mode != "dfisheye":
                raise FileNotFoundError(f"no {mode} file")
            m, proj, preview = modes[mode]
            return project.RenderSource(m, ("f",), proj, False, preview, m)

        monkeypatch.setattr(render, "load", lambda p: {})
        monkeypatch.setattr(render, "resolve_source", fake)
        return render.PanoExporter(tmp_path, tmp_path / "clips")

    def test_unavailable_recorded_mode_falls_back_to_auto_with_a_warning(
        self, tmp_path, monkeypatch, clip, caplog
    ):
        ex = self._exporter(tmp_path, monkeypatch, available={"dfisheye"})
        with caplog.at_level(logging.WARNING):
            src = ex._source(clip, "sdk")
        assert src.mode == "dfisheye"
        assert "'sdk' unavailable" in caplog.text and "no sdk file" in caplog.text

    def test_better_source_than_the_recorded_preview_one_is_suggested(
        self, tmp_path, monkeypatch, clip, caplog
    ):
        ex = self._exporter(tmp_path, monkeypatch, available={"dfisheye", "sdk"})
        with caplog.at_level(logging.WARNING):
            src = ex._source(clip, "dfisheye")
        assert src.mode == "dfisheye"  # the recorded source is still what is rendered
        assert "--pano-source auto" in caplog.text

    def test_recorded_preview_source_without_a_better_one_is_silent(
        self, tmp_path, monkeypatch, clip, caplog
    ):
        ex = self._exporter(tmp_path, monkeypatch, available={"dfisheye"})
        with caplog.at_level(logging.WARNING):
            assert ex._source(clip, "dfisheye").mode == "dfisheye"
        assert caplog.text == ""


# --------------------------------------------------------------------------- render record (#11)
def test_source_flowstate_by_mode_and_sidecar(tmp_path: Path) -> None:
    eq = tmp_path / "001.equirect.mp4"
    assert project.source_flowstate("dfisheye", ["a_00_.insv"]) is False
    assert project.source_flowstate("proxy", ["a.lrv"]) is False
    assert project.source_flowstate("sdk", [str(eq)]) is None  # no sidecar: unknown
    project.equirect_sidecar(eq).write_text(json.dumps({"stitch_args": ["-x"]}), "utf-8")
    assert project.source_flowstate("sdk", [str(eq)]) is False
    project.equirect_sidecar(eq).write_text(
        json.dumps({"stitch_args": ["-enable_flowstate"]}), "utf-8"
    )
    assert project.source_flowstate("sdk", [str(eq)]) is True
    assert project.source_flowstate("studio", ["export.mp4"]) is None  # assumed, not recorded


DFISH = {"mode": "dfisheye", "levelled": False}
PLAIN_SDK = {"mode": "sdk", "levelled": False}
FLOW_SDK = {"mode": "sdk", "levelled": True}


@pytest.mark.parametrize(
    "recs",
    [
        [("001_a.mp4", DFISH), ("002_b.mp4", DFISH)],
        [("001_a.mp4", PLAIN_SDK), ("002_b.mp4", PLAIN_SDK)],
        [("001_a.mp4", DFISH)],
        [],
    ],
)
def test_uniform_360_sources_do_not_warn(recs) -> None:
    assert render.source_mix_warning(recs) is None


def test_mixed_or_unlevelled_360_sources_warn_once_with_the_clips() -> None:
    msg = render.source_mix_warning([("001_a.mp4", PLAIN_SDK), ("002_b.mp4", DFISH)])
    assert "mixed" in msg and "001_a.mp4" in msg and "002_b.mp4" in msg
    assert "IMU levelling" not in msg
    msg = render.source_mix_warning([("001_a.mp4", FLOW_SDK), ("002_b.mp4", FLOW_SDK)])
    assert "IMU levelling" in msg and "001_a.mp4, 002_b.mp4" in msg
    assert "mixed" not in msg
    studio = {"mode": "studio", "levelled": True}
    msg = render.source_mix_warning([("001_a.mp4", studio), ("002_b.mp4", DFISH)])
    assert "mixed" in msg and "levelling" in msg


def test_clips_run_logs_one_pano_mixed_sources_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from cutpoint import jsonout, planning  # noqa: PLC0415

    got = []
    monkeypatch.setattr(jsonout, "warn", lambda code, msg, files=(): got.append((code, files)))
    recs = [
        ("001_a.mp4", PLAIN_SDK),
        ("002_b.mp4", DFISH),
        ("003_flat.mp4", None),  # not a 360 clip
    ]
    with caplog.at_level(logging.WARNING):
        planning.warn_pano_sources(recs, tmp_path)
    assert len(caplog.records) == 1 and "002_b.mp4" in caplog.text
    assert got == [(render.MIXED_SOURCES, [tmp_path / "001_a.mp4", tmp_path / "002_b.mp4"])]
    got.clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        planning.warn_pano_sources([("001_a.mp4", DFISH), ("002_b.mp4", DFISH)], None)
    assert got == [] and caplog.text == ""


def test_find_studio_export_does_not_take_another_recordings_export(home, tmp_path, monkeypatch):
    """A207: an export named with another recording's date and time, or by a clip number
    two recordings in the camera folder share, is not the clip's."""
    monkeypatch.setattr(
        ffmpeg_utils, "probe", lambda p: SimpleNamespace(width=200, height=100, duration=1.0)
    )
    cam = tmp_path / "cam"
    clip = x3clip(insv=[str(write(cam / "VID_20260101_100000_00_001.insv"))], duration=1.0)
    other = write(cam / "export" / "VID_20250505_090000_00_001.mp4")  # another 001
    assert project.find_studio_export(clip)[0] is None
    by_number = write(cam / "export" / "trip_001.mp4")
    assert project.find_studio_export(clip)[0] == by_number  # one recording has 001
    write(cam / "VID_20250505_090000_00_001.insv")  # now two recordings have it
    found, why = project.find_studio_export(clip)
    assert found is None and "trip_001.mp4: named by clip number 001 only" in why
    own = write(cam / "export" / "VID_20260101_100000_00_001.mp4")
    assert project.find_studio_export(clip)[0] == own
    assert other.is_file()
    # two camera folders of one project, each with one 029, and one shared export folder
    shared = tmp_path / "360-studio"
    by_number = write(shared / "trip_029.mp4")
    two = [
        x3clip(
            clip_id="029",
            insv=[str(write(tmp_path / sub / f"VID_{stamp}_00_029.insv"))],
            duration=1.0,
        )
        for sub, stamp in (("a", "20240831_194807"), ("b", "20260122_132929"))
    ]
    assert project.find_studio_export(two[0], [shared])[0] == by_number  # ids not yet given
    x3.assign_ids(two)  # as the project's pano.json gives them: the long ids
    for c in two:
        found, why = project.find_studio_export(c, [shared])
        assert found is None and "trip_029.mp4: named by clip number 029 only" in why


class TestFormatRate:
    """#2186 PR1: ``Format360.fps`` is a whole number or a Fraction; whole rates change nothing."""

    def _args(self, clip, tmp_path, fps, monkeypatch):
        monkeypatch.setattr(render, "probe", lambda p: media_info(duration=1.0))
        calls: list[list[str]] = []

        def run(args, cwd=None):
            calls.append(args)
            Path(args[-1]).write_bytes(b"x")
            return ""

        monkeypatch.setattr(render, "run", run)
        path = _path((0.0, 10.0, -5.0), (10.0, 10.0, -5.0))
        render.render_segment(
            clip, path, 3.0, 4.0, tmp_path / "g.mp4", src=_src("equirect", True),
            work_dir=tmp_path, fmt=render.Format360(640, 360, fps),
        )  # fmt: skip
        return [a.replace(str(tmp_path), "<tmp>").replace("\\", "/") for a in calls[0]]

    ARGS_30: ClassVar[list[str]] = [
        "ffmpeg", "-y", "-v", "error", "-ss", "3.000000", "-t", "1.000", "-i", "in.mp4",
        "-ss", "3.000000", "-t", "1.000", "-i", "LRV_20260101_100000_11_001.lrv",
        "-filter_complex",
        "[0:V]v360@cam=input=equirect:output=flat:rorder=ryp:yaw=10.000:pitch=-5.000:roll=0.000:"
        "h_fov=90.000:v_fov=58.716:w=640:h=360:interp=line,setpts=PTS-STARTPTS,fps=30:round=down,"
        "scale=in_range=pc:out_range=tv,setsar=1,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709,format=yuv420p[v]",
        "-filter_complex",
        "[1:a:0]aresample=48000:async=1:min_hard_comp=0.02:first_pts=0,"
        "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS,"
        "afade=t=in:st=0:d=0.250:curve=qsin,afade=t=out:st=0.750:d=0.250:curve=qsin[a]",
        "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-pix_fmt", "yuv420p", "-force_key_frames", "0.500", "-color_range", "tv",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-fps_mode", "cfr", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-t", "1.000", "-video_track_timescale", "90000", "-movflags", "+faststart",
        "<tmp>/.g.part.mp4",
    ]  # fmt: skip

    def test_a_whole_rate_builds_the_same_command_as_before(self, clip, tmp_path, monkeypatch):
        """Captured from origin/main (9f6fbad0) with ``Format360(640, 360, 30)``."""
        for fps in (30, Fraction(30)):
            assert self._args(clip, tmp_path, fps, monkeypatch) == self.ARGS_30

    @pytest.mark.parametrize(
        ("fps", "text", "timescale"),
        [
            (Fraction(24000, 1001), "24000/1001", "24000"),
            (Fraction(30000, 1001), "30000/1001", "90000"),
            (Fraction(60000, 1001), "60000/1001", "60000"),
        ],
    )
    def test_a_fractional_rate_reaches_ffmpeg_exact(
        self, clip, tmp_path, monkeypatch, fps, text, timescale
    ):
        args = self._args(clip, tmp_path, fps, monkeypatch)
        assert (
            f"setpts=PTS-STARTPTS,fps={text}:round=down,scale="
            in args[args.index("-filter_complex") + 1]
        )
        want = [a.replace("fps=30:", f"fps={text}:") for a in self.ARGS_30]
        # the clips' time scale (#2186 PR2): 90000 at 29.97, 60000 at 59.94
        want[want.index("-video_track_timescale") + 1] = timescale
        assert args == want
        assert not any("29.97" in a or "59.94" in a for a in args)

    @pytest.mark.parametrize(
        ("fps", "rate"),
        [(30, 30), (Fraction(60), 60), (Fraction(30000, 1001), "30000/1001"), (Fraction(25), 25)],
    )
    def test_the_rate_is_an_int_when_whole_and_json_round_trips(self, fps, rate):
        got = render.Format360(640, 360, fps).rate
        assert got == rate and type(got) is type(rate)
        assert Fraction(json.loads(json.dumps(got))) == fps
