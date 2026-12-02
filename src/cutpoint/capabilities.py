"""What this machine can use: GPU vendors present, working video encoders, transcription,
torch and the Insta360 Media SDK.

``cutpoint capabilities`` prints it. Three facts are kept apart on purpose: a vendor's
GPU being *present*, an encoder being *usable* (ffmpeg really encoded a short clip with
it) and what *transcription* runs on. Nothing here installs or downloads anything.
"""

from __future__ import annotations

import importlib.util
import platform
import re
import sys
from pathlib import Path
from typing import Any

from cutpoint.config import get_config
from cutpoint.errors import EncoderUnavailableError, FFmpegError
from cutpoint.ffmpeg_utils import (
    VIDEO_CODECS,
    _windows_display_adapters,
    find_encoder,
    run,
    video_encoder,
)

# Said in ``capabilities`` and before ``cutpoint 360 stitch`` when no NVIDIA GPU is found.
SDK_NEEDS_NVIDIA = (
    "The Insta360 Media SDK (cutpoint 360 stitch) needs an NVIDIA GPU and none was found "
    "here; stitching will likely fail. Use Insta360 Studio exports or the dual-fisheye "
    "preview instead."
)

_VENDORS = {
    "nvidia": ("0x10de", re.compile(r"nvidia", re.I)),
    "amd": ("0x1002", re.compile(r"amd|radeon", re.I)),
    "intel": ("0x8086", re.compile(r"intel", re.I)),
    "apple": ("0x106b", re.compile(r"apple", re.I)),
}
# Vendors that are only reported (``capabilities``): no decoder, encoder or device choice reads them.


def _adapters() -> list[str]:
    """Display adapters as ``vendor ids`` (Linux ``0x1002``) or driver names (Windows)."""
    if sys.platform.startswith("linux"):
        drm = Path("/sys/class/drm")
        return [p.read_text().strip().lower() for p in drm.glob("card*/device/vendor")]
    if sys.platform == "darwin":  # Apple Silicon: the GPU is in the SoC, there is no PCI id
        return ["apple"] if platform.machine() == "arm64" else []
    if sys.platform != "win32":
        return []
    return [desc for desc, _ in _windows_display_adapters()]


def gpu_vendors() -> dict[str, bool]:
    """Which GPU vendors have a display adapter here (hardware present, not a usable runtime)."""
    try:
        adapters = _adapters()
    except OSError:
        adapters = []
    return {
        name: any(vendor_id == a or pattern.search(a) for a in adapters)
        for name, (vendor_id, pattern) in _VENDORS.items()
    }


def _compiled_encoders() -> set[str]:
    """H.264 encoders this ffmpeg build lists (listed is not working)."""
    try:
        out = run(["ffmpeg", "-hide_banner", "-encoders"])
    except FFmpegError:
        return set()
    return {c for c in VIDEO_CODECS.values() if re.search(rf"\s{c}\s", out)}


# Lines of the text report (not JSON keys) for each non-NVIDIA vendor that is found.
_VENDOR_NOTES = {
    "amd": "AMD GPU found: not used for transcription; torch models use it only with a ROCm "
    "build of torch (see #1434)",
    "intel": "Intel GPU found: not used for transcription or torch models; VAAPI may encode "
    "on Linux (see #1434)",
    "apple": "Apple Silicon found: not used yet (see #1434)",
}


def _transcription() -> dict[str, Any]:
    from cutpoint.transcribe import cuda_available  # noqa: PLC0415 - may import ctranslate2

    cuda = cuda_available()
    return {
        "engine": "faster-whisper",
        "device": "cuda" if cuda else "cpu",
        "note": "NVIDIA CUDA is used when its libraries load; AMD and other GPUs are not used "
        "for transcription, which runs on the CPU.",
    }


def _nvidia_driver_usable() -> bool:
    from cutpoint.events import setup  # noqa: PLC0415

    return setup.nvidia_usable()


def nvidia_present() -> bool:
    """True when an NVIDIA GPU is here: its display adapter or a driver that answers."""
    return gpu_vendors()["nvidia"] or _nvidia_driver_usable()


def _gpu_backend(torch: Any, cuda_available: bool) -> tuple[str, str | None]:
    """The GPU backend torch reaches: ``cuda`` (NVIDIA), ``rocm`` (``torch.version.hip``; HIP
    answers ``torch.cuda.is_available()`` too), ``xpu`` (Intel), ``mps`` (Apple) or ``none``,
    with the build version (of the CUDA or ROCm build, also for ``none``). Reporting only: no
    device is chosen from it, and none of these checks initialises a device."""
    hip = getattr(torch.version, "hip", None)
    if cuda_available:
        return ("rocm", hip) if hip else ("cuda", torch.version.cuda)
    xpu = getattr(torch, "xpu", None)
    try:
        if xpu is not None and xpu.is_available():
            return "xpu", getattr(torch.version, "xpu", None)
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps", None
    except (RuntimeError, OSError):
        pass
    return "none", hip or torch.version.cuda


def _torch(nvidia_driver: bool) -> dict[str, Any]:
    """Whether torch (``events`` extra) is installed, its CUDA build and whether it reaches the
    GPU; ``warning`` and ``fix`` when a usable NVIDIA driver is here but torch cannot use it."""
    from cutpoint import extras  # noqa: PLC0415

    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_build": None,
        "cuda_available": False,
        "backend": None,
        "backend_version": None,
        "error": None,
        "warning": None,
        "fix": None,
    }
    if importlib.util.find_spec("torch") is None:
        info["fix"] = (
            f"it comes with the 'events' extra, {extras.LITE}; to add it: "
            f"{extras.install_hint('events')}"
        )
        return info
    try:
        import torch  # noqa: PLC0415 - optional and slow; only for this report

        info |= {
            "installed": True,
            "version": str(torch.__version__),
            "cuda_build": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
        }
        info["backend"], info["backend_version"] = _gpu_backend(torch, info["cuda_available"])
    except (ImportError, OSError, RuntimeError) as err:  # e.g. a DLL that fails to load
        info |= {"installed": True, "error": f"{type(err).__name__}: {err}"}
        return info
    if info["cuda_available"] or not nvidia_driver:
        return info
    build = info["cuda_build"]
    if build is None:
        info["warning"] = (
            f"torch {info['version']} is a CPU-only build, but this machine has a usable "
            "NVIDIA GPU: events, crash detection and 360 views run on the CPU, much slower."
        )
        info["fix"] = extras.torch_cuda_hint()
    else:
        info["warning"] = (
            f"torch {info['version']} is a CUDA {build} build but cannot use the NVIDIA GPU; "
            f"the driver is probably too old for CUDA {build}."
        )
        info["fix"] = "update the NVIDIA driver" + (
            ""
            if build == "12.6"
            else f", or install the CUDA 12.6 build: {extras.torch_cuda_hint()}"
        )
    return info


def _insta360_sdk(nvidia: bool) -> dict[str, Any]:
    """Where the Insta360 Media SDK is, and whether the NVIDIA GPU it needs is here."""
    from cutpoint.pano.project import sdk_location, sdk_version  # noqa: PLC0415

    info: dict[str, Any] = {
        "found": False,
        "path": None,
        "origin": "none",
        "version": None,
        "error": None,
        "nvidia_gpu_present": nvidia,
        "warning": None if nvidia else SDK_NEEDS_NVIDIA,
    }
    try:
        exe, origin = sdk_location()
    except ValueError as err:  # a malformed ``pano`` config section
        info["error"] = str(err)
        return info
    if exe is not None:
        info |= {
            "found": exe.is_file(),
            "path": str(exe),
            "origin": origin,
            "version": sdk_version(exe),
        }
    return info


def report() -> dict[str, Any]:
    """The capability report ``cutpoint capabilities`` prints (JSON-serialisable)."""
    from cutpoint import extras  # noqa: PLC0415

    compiled = _compiled_encoders()
    encoders: dict[str, Any] = {}
    for kind, codec in VIDEO_CODECS.items():
        enc, errors = find_encoder(kind, refresh=True)
        encoders[kind] = {
            "codec": codec,
            "listed_by_ffmpeg": codec in compiled,
            "usable": enc is not None,
            "device": enc.device if enc else None,
            "error": "; ".join(errors) or None,
        }
    requested = get_config().video_encoder
    active: dict[str, Any] = {"requested": requested}
    try:
        enc = video_encoder()
        active |= {"kind": enc.kind, "codec": enc.codec, "device": enc.device, "error": None}
    except EncoderUnavailableError as err:
        active |= {"kind": None, "codec": None, "device": None, "error": str(err)}
    vendors = gpu_vendors()
    nvidia_driver = _nvidia_driver_usable()
    # torch must load its own CUDA/cuDNN DLLs before _transcription() loads ctranslate2's (the
    # gpu extra's newer cuDNN): on Windows, the other order makes `import torch` fail.
    torch_info = _torch(nvidia_driver)
    return {
        "edition": extras.edition(),
        "platform": sys.platform,
        "gpu_vendors_present": vendors,
        "video_encoders": encoders,
        "active_video_encoder": active,
        "transcription": _transcription(),
        "torch": torch_info,
        "insta360_sdk": _insta360_sdk(vendors["nvidia"] or nvidia_driver),
    }


def format_report(data: dict[str, Any]) -> str:
    """The report as text for people."""
    v = data["gpu_vendors_present"]
    lite = " (no torch: the 'events' extra is not installed)" if data["edition"] == "lite" else ""
    lines = [
        f"Edition: {data['edition']}{lite}",
        f"GPU vendors present: NVIDIA {'yes' if v['nvidia'] else 'no'}, "
        f"AMD {'yes' if v['amd'] else 'no'}, Intel {'yes' if v.get('intel') else 'no'}, "
        f"Apple {'yes' if v.get('apple') else 'no'} "
        "(hardware only; says nothing about usable runtimes)",
        "Video encoders (a short clip was really encoded with each):",
    ]
    for kind, e in data["video_encoders"].items():
        state = "usable" if e["usable"] else f"not usable ({e['error'] or 'no device'})"
        dev = f" on {e['device']}" if e["device"] else ""
        lines.append(f"  {kind:<6} {e['codec']:<11} {state}{dev}")
    a = data["active_video_encoder"]
    chosen = a["error"]
    if a["kind"]:
        chosen = a["codec"] + (f" on {a['device']}" if a["device"] else "")
    lines.append(f"Active video encoder: {chosen} (requested: {a['requested']})")
    t = data["transcription"]
    lines.append(f"Transcription: {t['engine']} on {t['device']}. {t['note']}")
    lines += [f"  {msg}" for name, msg in _VENDOR_NOTES.items() if v.get(name)]
    tc = data["torch"]
    if not tc["installed"]:
        lines.append(f"torch: not installed ({tc['fix']})")
    elif tc["error"]:
        lines.append(f"torch: installed but does not load ({tc['error']})")
    else:
        backend = tc.get("backend")
        build = f"CUDA {tc['cuda_build']} build" if tc["cuda_build"] else "CPU-only build"
        gpu = "uses the GPU" if tc["cuda_available"] else "runs on the CPU"
        if backend == "rocm":
            build = f"ROCm {tc['backend_version']} build"
        elif backend in ("xpu", "mps"):
            build = f"{backend.upper()} backend"
            gpu = "reaches the GPU, not used yet (see #1434)"
        lines.append(f"torch: {tc['version']}, {build}, {gpu}")
    if tc["warning"]:
        lines += [f"  WARNING: {tc['warning']}", f"  Fix: {tc['fix']}"]
    sdk = data["insta360_sdk"]
    if sdk["error"]:
        state = f"not checked ({sdk['error']})"
    elif sdk["found"]:
        state = f"found at {sdk['path']} ({sdk['origin']})"
    elif sdk["path"]:
        state = f"not found: {sdk['path']} ({sdk['origin']}) does not exist"
    else:
        state = "not found"
    gpu = "yes" if sdk["nvidia_gpu_present"] else "no"
    lines.append(f"Insta360 Media SDK: {state}; NVIDIA GPU (needed): {gpu}")
    if sdk["warning"]:
        lines.append(f"  WARNING: {sdk['warning']}")
    return "\n".join(lines)
