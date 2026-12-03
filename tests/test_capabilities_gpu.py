"""torch / CUDA and Insta360 SDK status in ``cutpoint capabilities``, the CUDA reinstall hint
per install type, and the ``360 stitch`` no-NVIDIA warning. Everything external is stubbed."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import run_json
from cutpoint import capabilities, extras, ffmpeg_utils
from cutpoint.pano import cli as pano_cli
from cutpoint.pano import project, stitch

# --------------------------------------------------------------------------- torch


@pytest.fixture
def torch_stub(monkeypatch):
    """Install a fake ``torch``; call ``make(version, cuda_build, available)``."""
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda n, *a: object() if n == "torch" else real(n, *a)
    )
    monkeypatch.setattr(extras, "torch_cuda_hint", lambda: "CUDA-HINT")

    def make(version="2.6.0", build=None, available=False):
        fake = SimpleNamespace(
            __version__=version,
            version=SimpleNamespace(cuda=build),
            cuda=SimpleNamespace(is_available=lambda: available),
        )
        monkeypatch.setitem(sys.modules, "torch", fake)

    return make


def test_torch_not_installed(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None)
    monkeypatch.setattr(extras, "install_hint", lambda extra: f"HINT[{extra}]")
    info = capabilities._torch(True)
    assert info["installed"] is False
    assert "not available in Cutpoint lite" in info["fix"]
    assert info["fix"].endswith("HINT[events]")


def test_torch_import_error_is_captured(torch_stub, monkeypatch):
    torch_stub()
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    info = capabilities._torch(True)
    assert info["installed"] is True and "torch" in info["error"]
    assert info["warning"] is None


def test_torch_cpu_build_with_nvidia_warns(torch_stub):
    torch_stub(build=None)
    info = capabilities._torch(True)
    assert "CPU-only" in info["warning"]
    assert info["fix"] == "CUDA-HINT"


@pytest.mark.parametrize(
    ("build", "fix_has_hint"), [("12.6", False), ("13.0", True)], ids=["cu126", "other"]
)
def test_torch_cuda_build_without_gpu_advises_driver(torch_stub, build, fix_has_hint):
    torch_stub(build=build)
    info = capabilities._torch(True)
    assert f"CUDA {build} build" in info["warning"]
    assert info["fix"].startswith("update the NVIDIA driver")
    assert ("CUDA-HINT" in info["fix"]) is fix_has_hint


@pytest.mark.parametrize(
    ("nvidia", "build", "available"),
    [(False, None, False), (True, "12.6", True)],
    ids=["no-nvidia", "works"],
)
def test_torch_no_warning(torch_stub, nvidia, build, available):
    torch_stub(build=build, available=available)
    info = capabilities._torch(nvidia)
    assert info["installed"] and info["warning"] is None and info["fix"] is None


def test_report_probes_torch_before_transcription(monkeypatch):
    # On Windows the gpu extra's cuDNN, once loaded by the transcription probe, breaks `import torch`.
    calls = []
    for name in ("_torch", "_transcription", "_insta360_sdk"):
        monkeypatch.setattr(capabilities, name, lambda *a, n=name: calls.append(n) or {})
    monkeypatch.setattr(capabilities, "_compiled_encoders", lambda: set())
    monkeypatch.setattr(capabilities, "find_encoder", lambda kind, **kw: (None, []))
    monkeypatch.setattr(
        capabilities, "video_encoder", lambda: SimpleNamespace(kind="cpu", codec="x", device=None)
    )
    monkeypatch.setattr(capabilities, "gpu_vendors", lambda: {"nvidia": False, "amd": False})
    monkeypatch.setattr(capabilities, "_nvidia_driver_usable", lambda: False)
    monkeypatch.setattr(extras, "edition", lambda: "lite")
    monkeypatch.setattr(capabilities, "missing_models", lambda edition: [])
    data = capabilities.report()
    assert data["missing_models"] == []
    assert calls.index("_torch") < calls.index("_transcription")
    assert data["edition"] == "lite"


# --------------------------------------------------------------------------- vendors (#1434)

ALL_OFF = {"nvidia": False, "amd": False, "intel": False, "apple": False}


@pytest.mark.parametrize(
    ("adapters", "want"),
    [
        (["0x10de"], {"nvidia": True}),
        (["0x1002"], {"amd": True}),
        (["0x8086"], {"intel": True}),
        (["0x106b"], {"apple": True}),
        (["NVIDIA GeForce RTX 4090"], {"nvidia": True}),
        (["AMD Radeon RX 7900"], {"amd": True}),
        (["Intel(R) Arc(TM) A770 Graphics"], {"intel": True}),
        (["apple"], {"apple": True}),
        (["0x10de", "0x8086"], {"nvidia": True, "intel": True}),
        ([], {}),
    ],
)
def test_gpu_vendors_reads_ids_and_adapter_names(monkeypatch, adapters, want):
    monkeypatch.setattr(capabilities, "_adapters", lambda: adapters)
    assert capabilities.gpu_vendors() == {**ALL_OFF, **want}


@pytest.mark.parametrize(("machine", "want"), [("arm64", ["apple"]), ("x86_64", [])])
def test_adapters_on_macos_report_apple_silicon_only(monkeypatch, machine, want):
    monkeypatch.setattr(capabilities.sys, "platform", "darwin")
    monkeypatch.setattr(capabilities.platform, "machine", lambda: machine)
    assert capabilities._adapters() == want


def test_adapters_on_linux_read_sysfs_vendor_ids(monkeypatch, tmp_path):
    for i, vendor in enumerate(["0x8086\n", "0x10DE\n"]):
        dev = tmp_path / f"card{i}" / "device"
        dev.mkdir(parents=True)
        (dev / "vendor").write_text(vendor)
    monkeypatch.setattr(capabilities.sys, "platform", "linux")
    monkeypatch.setattr(capabilities, "Path", lambda _p: tmp_path)
    assert sorted(capabilities._adapters()) == ["0x10de", "0x8086"]


def test_adapters_on_windows_use_driver_names(monkeypatch):
    monkeypatch.setattr(capabilities.sys, "platform", "win32")
    monkeypatch.setattr(
        capabilities, "_windows_display_adapters", lambda: [("Intel(R) UHD Graphics", "31.0")]
    )
    assert capabilities._adapters() == ["Intel(R) UHD Graphics"]


OLD_NOTE = (
    "NVIDIA CUDA is used when its libraries load; AMD and other GPUs are not used "
    "for transcription, which runs on the CPU."
)


def test_transcription_note_is_the_same_whatever_vendors_are_present(monkeypatch):
    monkeypatch.setattr("cutpoint.transcribe.cuda_available", lambda: False)
    assert capabilities._transcription()["note"] == OLD_NOTE


def test_vendor_notes_are_text_lines_not_json_keys(sdk, torch_stub):
    torch_stub()
    data = _data(capabilities._torch(False), capabilities._insta360_sdk(False))
    data["gpu_vendors_present"] = {**ALL_OFF, "intel": True, "apple": True, "amd": True}
    text = capabilities.format_report(data)
    assert (
        "  Intel GPU found: not used for transcription or torch models; VAAPI may encode "
        "on Linux (see #1434)" in text
    )
    assert "  Apple Silicon found: not used yet (see #1434)" in text
    assert (
        "  AMD GPU found: not used for transcription; torch models use it only with a ROCm" in text
    )
    assert "not used yet" not in next(ln for ln in text.splitlines() if "Intel GPU found" in ln)
    data["gpu_vendors_present"] = {**ALL_OFF, "nvidia": True}
    assert "GPU found" not in capabilities.format_report(data)
    assert data["transcription"] == {"engine": "faster-whisper", "device": "cpu", "note": "n"}


def test_format_report_lists_every_vendor_and_tolerates_old_dicts(sdk, torch_stub):
    torch_stub()
    data = _data(capabilities._torch(False), capabilities._insta360_sdk(False))
    data["gpu_vendors_present"] = {**ALL_OFF, "intel": True}
    first = capabilities.format_report(data).splitlines()[1]
    assert first.startswith("GPU vendors present: NVIDIA no, AMD no, Intel yes, Apple no (")
    data["gpu_vendors_present"] = {"nvidia": True, "amd": False}  # a report without the new keys
    assert "NVIDIA yes, AMD no, Intel no, Apple no" in capabilities.format_report(data)


def test_vendors_that_are_only_reported_change_no_behaviour(monkeypatch):
    """Intel and Apple present: decoders, the auto encoder order and nvidia_present stay as
    without them."""
    from cutpoint import ffmpeg_utils as fu  # noqa: PLC0415
    from cutpoint.events import setup  # noqa: PLC0415

    monkeypatch.setattr(
        capabilities, "gpu_vendors", lambda: {**ALL_OFF, "intel": True, "apple": True}
    )
    monkeypatch.setattr(setup, "nvidia_usable", lambda: False)
    monkeypatch.setattr(fu, "vaapi_devices", lambda: ["/dev/dri/renderD128"])
    monkeypatch.setattr(fu, "_is_amd_node", lambda _d: True)  # would match if amd were read
    assert capabilities.nvidia_present() is False
    assert fu.decoder_candidates() == []
    # auto encoder order never reads the vendors: it probes encoders
    monkeypatch.setattr(capabilities, "gpu_vendors", lambda: pytest.fail("vendors read"))
    monkeypatch.setattr(fu, "find_encoder", lambda kind, **kw: (None, []))
    monkeypatch.setattr(fu, "get_config", lambda: SimpleNamespace(video_encoder="auto"))
    assert fu._pick_encoder("auto") == fu.VideoEncoder("cpu")


def test_nvidia_and_amd_decoders_are_the_same_with_intel_and_apple_present(monkeypatch):
    from cutpoint import ffmpeg_utils as fu  # noqa: PLC0415

    node = "/dev/dri/renderD128"
    monkeypatch.setattr(fu, "vaapi_devices", lambda: [node])
    monkeypatch.setattr(fu, "_is_amd_node", lambda _d: True)
    for extra in (False, True):
        vendors = {"nvidia": True, "amd": True, "intel": extra, "apple": extra}
        monkeypatch.setattr(capabilities, "gpu_vendors", lambda v=vendors: v)
        monkeypatch.setattr(capabilities, "nvidia_present", lambda: True)
        assert fu.decoder_candidates() == [fu.HwDecoder("cuda"), fu.HwDecoder("vaapi", node)]


# --------------------------------------------------------------------------- torch backend kind


def _fake_torch(monkeypatch, *, cuda=None, hip=None, available=False, xpu=None, mps=None):
    """A fake ``torch``; ``xpu``/``mps`` are ``is_available`` results, None = no such backend."""
    fake = SimpleNamespace(
        __version__="2.9.0",
        version=SimpleNamespace(cuda=cuda, hip=hip),
        cuda=SimpleNamespace(is_available=lambda: available),
        backends=SimpleNamespace(),
    )
    if xpu is not None:
        fake.xpu = SimpleNamespace(is_available=lambda: xpu)
    if mps is not None:
        fake.backends.mps = SimpleNamespace(is_available=lambda: mps)
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda n, *a: object() if n == "torch" else None
    )


@pytest.mark.parametrize(
    ("kw", "backend", "version"),
    [
        ({"cuda": "12.6", "available": True}, "cuda", "12.6"),
        ({"hip": "6.2.41", "available": True}, "rocm", "6.2.41"),
        ({"xpu": True}, "xpu", None),
        ({"mps": True}, "mps", None),
        ({"xpu": False, "mps": False}, "none", None),
        ({"cuda": "12.6"}, "none", "12.6"),  # a CUDA build that reaches no GPU
        ({"hip": "6.2.41"}, "none", "6.2.41"),
        ({}, "none", None),  # a torch without xpu or mps
    ],
)
def test_torch_backend_kind(monkeypatch, kw, backend, version):
    _fake_torch(monkeypatch, **kw)
    info = capabilities._torch(False)
    assert (info["backend"], info["backend_version"]) == (backend, version)


def test_torch_backend_existing_keys_are_unchanged_on_cuda(monkeypatch):
    _fake_torch(monkeypatch, cuda="12.6", available=True)
    info = capabilities._torch(True)
    assert info | {"backend": None, "backend_version": None} == {
        "installed": True,
        "version": "2.9.0",
        "cuda_build": "12.6",
        "cuda_available": True,
        "backend": None,
        "backend_version": None,
        "error": None,
        "warning": None,
        "fix": None,
    }


def test_torch_backend_probe_failure_is_none_not_a_crash(monkeypatch):
    _fake_torch(monkeypatch, xpu=True)

    def boom():
        raise RuntimeError("xpu runtime")

    sys.modules["torch"].xpu.is_available = boom
    assert capabilities._torch(False)["backend"] == "none"


@pytest.mark.parametrize(
    ("kw", "text"),
    [
        ({"cuda": "12.6", "available": True}, "torch: 2.9.0, CUDA 12.6 build, uses the GPU"),
        ({"hip": "6.2", "available": True}, "torch: 2.9.0, ROCm 6.2 build, uses the GPU"),
        ({"xpu": True}, "torch: 2.9.0, XPU backend, reaches the GPU, not used yet (see #1434)"),
        ({"mps": True}, "torch: 2.9.0, MPS backend, reaches the GPU, not used yet (see #1434)"),
        ({"cuda": "12.6"}, "torch: 2.9.0, CUDA 12.6 build, runs on the CPU"),
    ],
)
def test_format_report_names_the_torch_backend(sdk, monkeypatch, kw, text):
    _fake_torch(monkeypatch, **kw)
    data = _data(capabilities._torch(False), capabilities._insta360_sdk(False))
    assert text in capabilities.format_report(data).splitlines()


# --------------------------------------------------------------------------- Insta360 SDK


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    monkeypatch.delenv("CUTPOINT_INSTA360_SDK", raising=False)
    monkeypatch.setattr(project, "find_sdk", lambda: None)
    monkeypatch.setattr(project, "pano_config", dict)
    return tmp_path


def test_sdk_found(sdk, monkeypatch):
    exe = sdk / "MediaSDK-3.1.5-x" / "stitcher"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    monkeypatch.setenv("CUTPOINT_INSTA360_SDK", str(exe))
    info = capabilities._insta360_sdk(True)
    assert info["found"] is True and info["origin"] == "env"
    assert info["version"] == "3.1.5" and info["warning"] is None


def test_sdk_configured_path_missing(sdk, monkeypatch):
    monkeypatch.setattr(project, "pano_config", lambda: {"sdk_exe": str(sdk / "nope")})
    info = capabilities._insta360_sdk(True)
    assert info["found"] is False and info["origin"] == "config" and info["path"]


def test_sdk_malformed_pano_config(sdk, monkeypatch):
    def bad():
        raise ValueError("'pano' must be an object")

    monkeypatch.setattr(project, "pano_config", bad)
    info = capabilities._insta360_sdk(True)
    assert info["found"] is False and "must be an object" in info["error"]


# --------------------------------------------------------------------------- format_report


def _data(torch_info, sdk_info, edition="full"):
    ok = {"kind": None, "error": "x", "codec": None, "device": None, "requested": "auto"}
    return {
        "edition": edition,
        "platform": "linux",
        "gpu_vendors_present": {"nvidia": False, "amd": False, "intel": False},
        "video_encoders": {},
        "active_video_encoder": ok,
        "transcription": {"engine": "faster-whisper", "device": "cpu", "note": "n"},
        "torch": torch_info,
        "insta360_sdk": sdk_info,
    }


def test_format_report_has_torch_and_sdk_lines(sdk, torch_stub):
    torch_stub(version="2.6.0+cpu", build=None)
    text = capabilities.format_report(
        _data(capabilities._torch(True), capabilities._insta360_sdk(False))
    )
    torch_line = next(ln for ln in text.splitlines() if ln.startswith("torch:"))
    assert (
        "2.6.0+cpu" in torch_line and "CPU-only" in torch_line and "runs on the CPU" in torch_line
    )
    assert "Fix: CUDA-HINT" in text
    sdk_line = next(ln for ln in text.splitlines() if ln.startswith("Insta360 Media SDK:"))
    assert "not found" in sdk_line and sdk_line.endswith("no")
    with_gpu = capabilities.format_report(
        _data(capabilities._torch(True), capabilities._insta360_sdk(True))
    )
    sdk_line = next(ln for ln in with_gpu.splitlines() if ln.startswith("Insta360 Media SDK:"))
    assert sdk_line.endswith("yes") and capabilities.SDK_NEEDS_NVIDIA not in with_gpu
    assert capabilities.SDK_NEEDS_NVIDIA in text


@pytest.mark.parametrize(
    ("edition", "line"),
    [("full", "Edition: full"), ("lite", "Edition: lite")],
)
def test_format_report_starts_with_the_edition(sdk, torch_stub, edition, line):
    torch_stub()
    data = _data(capabilities._torch(False), capabilities._insta360_sdk(False), edition)
    assert capabilities.format_report(data).splitlines()[0].startswith(line)


# --------------------------------------------------------------------------- extras


class _Dist:
    def __init__(self, provides, requires):
        self.metadata = SimpleNamespace(get_all=lambda k: provides)
        self.requires = requires


def _fake_metadata(monkeypatch, dist, installed):
    def distribution(name):
        if name == "cutpoint":
            if dist is None:
                raise extras.importlib.metadata.PackageNotFoundError(name)
            return dist
        if name in installed:
            return object()
        raise extras.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(extras.importlib.metadata, "distribution", distribution)


def test_extras_in_use(monkeypatch):
    dist = _Dist(
        ["events", "gpu", "win", "all", "ui"],
        [
            'torch>=2; extra == "events"',
            'numpy; extra == "events"',
            'nvidia-cublas; extra == "gpu"',
            'pywin32; sys_platform == "win32" and extra == "win"',
            'rich; extra == "all"',
            "requests",
        ],
    )
    monkeypatch.setattr(extras.sys, "platform", "linux")
    _fake_metadata(monkeypatch, dist, {"torch", "numpy", "rich"})
    # gpu is missing a package; win has no requirement on linux; all is never listed; ui is an
    # empty alias (no requirements) and is never listed
    assert extras.extras_in_use() == ["events"]
    _fake_metadata(monkeypatch, None, set())
    assert extras.extras_in_use() == []


def _install(monkeypatch, receipt=None, direct_url=None, uv=False, in_use=()):
    monkeypatch.setattr(extras, "_tool_receipt", lambda: receipt)
    monkeypatch.setattr(extras, "_direct_url", lambda: direct_url)
    monkeypatch.setattr(extras, "uv_managed", lambda: uv)
    monkeypatch.setattr(extras, "extras_in_use", lambda: list(in_use))
    monkeypatch.setattr(extras.sys, "executable", "/py/python")


def test_hint_clone_uv_sync(monkeypatch, tmp_path):
    clone = tmp_path / "clone"
    monkeypatch.setattr(extras.sys, "prefix", str(clone / ".venv"))
    info = {"url": clone.as_uri(), "dir_info": {"editable": True}}
    _install(monkeypatch, direct_url=info, uv=True, in_use=["gpu"])
    assert extras.torch_cuda_hint() == extras.UV_SYNC
    assert extras.UV_SYNC.startswith("uv sync (without --no-group full or UV_NO_GROUP=full")


def test_hint_clone_other_env_uses_uv_pip(monkeypatch, tmp_path):
    monkeypatch.setattr(extras.sys, "prefix", str(tmp_path / "other"))
    clone = tmp_path / "clone"
    info = {"url": clone.as_uri(), "dir_info": {"editable": True}}
    _install(monkeypatch, direct_url=info, uv=True)
    hint = extras.torch_cuda_hint()
    assert hint.startswith("uv pip install --python") and "[events]" in hint
    assert "--reinstall-package torch" in hint


@pytest.mark.parametrize("pypi", [True, False], ids=["pypi", "clone"])
def test_hint_pip(monkeypatch, pypi):
    _install(monkeypatch, direct_url={} if pypi else None, uv=False, in_use=["gpu"])
    monkeypatch.setattr(extras, "_python", lambda: ("/py/python", ""))
    hint = extras.torch_cuda_hint()
    if pypi:
        version = importlib.metadata.version("cutpoint")
        assert hint.startswith(f'/py/python -m pip install "cutpoint[events,gpu]=={version}"')
        assert f"--extra-index-url {extras.TORCH_INDEX} --force-reinstall" in hint
    else:
        assert hint.startswith('/py/python -m pip install -e ".[events,gpu]"')
        assert "--force-reinstall" in hint


def test_hint_uv_pypi_install(monkeypatch):
    _install(monkeypatch, direct_url={}, uv=True)
    hint = extras.torch_cuda_hint()
    assert hint.startswith('uv pip install --python "/py/python" "cutpoint[events]"')
    assert "--index-strategy unsafe-best-match" in hint
    assert "--reinstall-package torch" in hint


# --------------------------------------------------------------------------- 360 stitch


@pytest.mark.parametrize("nvidia", [False, True])
def test_stitch_warns_only_without_nvidia(monkeypatch, caplog, tmp_path, nvidia):
    clip = SimpleNamespace(
        clip_id="001", recording_id="001", number="001", source="a.insv", insv=[]
    )
    monkeypatch.setattr(pano_cli, "_project", lambda _p: Path(tmp_path))
    monkeypatch.setattr(project, "load", lambda _p: {"001": clip})
    monkeypatch.setattr(stitch, "stitch_clips", lambda clips, **_kw: [])
    monkeypatch.setattr(capabilities, "nvidia_present", lambda: nvidia)
    args = argparse.Namespace(
        project="p",
        clips=["001"],
        from_clips=None,
        segments=None,
        top=None,
        max_total=None,
        force=False,
        dry_run=True,
    )
    with caplog.at_level(logging.WARNING):
        pano_cli.cmd_stitch(args)
    warned = [r for r in caplog.records if r.getMessage() == capabilities.SDK_NEEDS_NVIDIA]
    assert bool(warned) is (not nvidia)
    if warned:
        assert warned[0].levelno == logging.WARNING


# --------------------------------------------------------------------------- no ffmpeg


@pytest.mark.parametrize("tool", ["CUTPOINT_FFMPEG", "CUTPOINT_FFPROBE"])
def test_capabilities_without_ffmpeg_is_an_ffmpeg_missing_error(
    monkeypatch, capsys, tmp_path, tool
):
    """`capabilities` said ok, exit 0 and "encoding with libx264" with no ffmpeg (#1476)."""
    monkeypatch.setenv("CUTPOINT_FFMPEG", str(tmp_path / "ffmpeg"))
    monkeypatch.setenv("CUTPOINT_FFPROBE", str(tmp_path / "ffprobe"))
    (tmp_path / "ffmpeg").touch()
    (tmp_path / "ffprobe").touch()
    monkeypatch.setenv(tool, str(tmp_path / "missing"))
    ffmpeg_utils.find_tool.cache_clear()

    def probed(*_a, **_k):
        raise AssertionError("no encoder probe without ffmpeg")

    monkeypatch.setattr(capabilities, "report", probed)
    code, doc = run_json(capsys, ["capabilities"])
    assert code == 1 and doc["ok"] is False
    assert doc["error"]["code"] == "ffmpeg_missing" and tool in doc["error"]["message"]
