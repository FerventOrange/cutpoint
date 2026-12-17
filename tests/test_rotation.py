"""Rotation metadata: a phone clip stored landscape with a display rotation is probed at the
size ffmpeg decodes it, and every reader, export and cache follows that."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import media_info, needs_ffmpeg
from cutpoint import category, clips, crash, encode, ffmpeg_utils
from cutpoint.events import overlays, visual
from cutpoint.events.common import Source, npz_cache_path
from cutpoint.ffmpeg_utils import find_tool, grab_images, probe, stream_rotation

STORED = (320, 180)


def _rotated(folder: Path, angle: int) -> Path:
    """A 2 s ``STORED`` H.264/AAC clip with a display rotation of ``angle`` (stream copy);
    skips when this ffmpeg writes none (``-display_rotation`` needs ffmpeg 6, the ``rotate``
    tag works on older muxers)."""
    ffmpeg = find_tool("ffmpeg")
    base = folder / "base.mp4"
    if not base.exists():
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i",
             f"testsrc2=s={STORED[0]}x{STORED[1]}:r=30:d=2", "-f", "lavfi", "-i", "sine=d=2",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(base)],
            check=True,
        )  # fmt: skip
    out = folder / f"rot{angle}.mp4"
    tries = (
        ["-display_rotation", str(angle), "-i", str(base), "-c", "copy"],
        ["-i", str(base), "-c", "copy", "-metadata:s:v", f"rotate={-angle % 360}"],
    )
    for args in tries:
        subprocess.run([ffmpeg, "-v", "error", "-y", *args, str(out)], check=False)
        if out.exists() and probe(out).rotation == angle % 360:
            return out
    pytest.skip("this ffmpeg writes no display rotation")


@needs_ffmpeg
@pytest.mark.parametrize(("angle", "size"), [(90, (180, 320)), (-90, (180, 320)), (180, STORED)])
def test_probe_reports_the_displayed_size(tmp_path, angle, size):
    info = probe(_rotated(tmp_path, angle))
    assert (info.width, info.height) == size
    assert info.rotation == angle % 360
    assert (info.stored_width, info.stored_height) == STORED


def test_stream_rotation_reads_the_matrix_then_the_old_tag():
    assert stream_rotation({"side_data_list": [{"rotation": -90}], "tags": {"rotate": "0"}}) == 270
    assert stream_rotation({"tags": {"rotate": "90"}}) == 270  # the tag turns clockwise
    assert stream_rotation({"side_data_list": [{"rotation": 45}]}) == 0  # no quarter turn
    assert stream_rotation({}) == 0


@needs_ffmpeg
def test_crash_windows_are_upright_and_not_squashed(tmp_path):
    _, frames = crash.decode_window(_rotated(tmp_path, 90), 0.0, 1.0, 2.0, width=64)
    assert frames.shape[1:3] == (114, 64)  # 180x320 displayed, 64 wide


@needs_ffmpeg
def test_a_rotated_clip_exports_portrait_without_a_rotation_tag(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = _rotated(tmp_path, 90)
    info = probe(src)
    fmt = encode.choose_format([info], vertical=False)
    assert (fmt.width, fmt.height) == (180, 320)
    out = tmp_path / "clip.mp4"
    encode.export_clip_checked(src, info, 0.0, 1.0, out, fmt, False)
    got = probe(out)
    assert (got.width, got.height, got.rotation) == (180, 320, 0)


@needs_ffmpeg
def test_a_crop_in_displayed_pixels_fits(tmp_path):
    src = _rotated(tmp_path, 90)
    crop, origin = clips._resolve_crop({"crop": "180:300:0:10"}, src, probe(src), None, None, {})
    assert (crop.w, crop.h, origin) == (180, 300, "segment")


@pytest.mark.parametrize(("rotation", "mirrored"), [(90, False), (0, True)])
def test_a_rotated_source_keeps_no_frames_on_the_gpu(monkeypatch, rotation, mirrored):
    """VAAPI is skipped and the CUDA pass downloads its frames, so ffmpeg turns them upright;
    also those of a source flipped top to bottom, whose angle is 0 (#1936)."""
    seen = []

    def args(path, **kw):
        seen.append(kw["hw"] if kw["hw"] is None else (kw["hw"].kind, kw["vf_cuda"]))
        raise RuntimeError("stop")

    monkeypatch.setattr(ffmpeg_utils, "decode_raw_args", args)
    info = media_info(rotation=rotation, mirrored=mirrored)
    monkeypatch.setattr(ffmpeg_utils, "probe", lambda path: info)
    for dec in (ffmpeg_utils.HwDecoder("cuda"), ffmpeg_utils.HwDecoder("vaapi", "/dev/dri/x")):
        monkeypatch.setattr(ffmpeg_utils, "decoder_for", lambda path, dec=dec: dec)
        with pytest.raises(RuntimeError):
            next(ffmpeg_utils.decode_raw("v.mp4", size=(2, 2), vf="a", vf_cuda="b"))
    assert seen == [("cuda", None), None]


def test_cache_keys_name_the_rotation_only_of_a_rotated_source(tmp_path, monkeypatch):
    src = tmp_path / "v.mp4"
    src.write_bytes(b"x")
    s = Source(src, 60.0, tmp_path / "cdir", [])
    params, p = visual.VisualParams(), crash.CrashParams()
    monkeypatch.setattr(ffmpeg_utils, "display_rotation", lambda path: 0)
    assert visual.cache_path(s, params) == npz_cache_path(s, "visual", params.key())
    assert crash._dense_cache(src, p).name == f"crashdense-{p.dense_key()}.json"
    assert "rot" not in overlays._read_key(s, [], [])
    assert category.rotated_name(category.CACHE_FILE, 0) == category.CACHE_FILE
    plain = (visual.cache_path(s, params), visual.light_cache_path(s), crash._dense_cache(src, p))
    monkeypatch.setattr(ffmpeg_utils, "display_rotation", lambda path: 90)
    turned = (visual.cache_path(s, params), visual.light_cache_path(s), crash._dense_cache(src, p))
    assert all(a != b for a, b in zip(plain, turned, strict=True))
    assert overlays._read_key(s, [], [])["rot"] == 90
    assert category.rotated_name(category.CACHE_FILE, 90) == "category-v4-rot90.json"


@needs_ffmpeg
def test_the_crop_cache_of_a_rotated_source_is_its_own(tmp_path, monkeypatch):
    from cutpoint import crop  # noqa: PLC0415

    src = _rotated(tmp_path, 90)
    calls = []
    monkeypatch.setattr(crop, "cropdetect_at", lambda s, t: calls.append(t) or (180, 320, 0, 0))
    crop.detect(src, media_info(src, 2.0, width=320, height=180))  # cached before the fix
    crop.detect(src, probe(src))
    assert len(calls) == 2 * len(crop.SAMPLE_FRACTIONS)


@needs_ffmpeg
def test_the_ui_proxy_and_stills_of_a_rotated_source_are_portrait(tmp_path):
    from cutpoint.ui.media import proxy_args  # noqa: PLC0415

    src = _rotated(tmp_path, 90)
    out = tmp_path / "proxy.mp4"
    cmd = proxy_args(src, out, ())
    subprocess.run([find_tool("ffmpeg"), *cmd[1:]], check=True)
    got = probe(out)
    assert got.height > got.width and got.rotation == 0
    still = cv2.imdecode(np.frombuffer(grab_images(src, 0.5, width=90)[0], np.uint8), 1)
    assert still.shape[:2] == (160, 90)


def test_the_bt601_guess_reads_the_stored_size():
    """Players guess BT.601 from the coded lines: a 720x480 clip turned upright is still SD."""
    assert encode.is_sd(media_info(width=480, height=720, rotation=90))
    assert not encode.is_sd(media_info(width=480, height=720))
