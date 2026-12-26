"""What this machine can use: GPU vendors present, working video encoders, transcription,
torch, the Insta360 Media SDK, its ffmpeg and the files it is missing.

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

import requests

from cutpoint import ffmpeg_build, paths
from cutpoint.config import get_config
from cutpoint.errors import EncoderUnavailableError, FFmpegError, FFmpegNotFoundError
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


# Download sizes (bytes) of the model files ``cutpoint setup`` fetches, for ``missing_models``:
# exact where setup checks a size, else the approximate size its docstring or the installer names.
_CLIP_SIZE = 1_700_000_000
_DETECTOR_SIZE = 167_000_000
_OLLAMA_MODEL_SIZE = 6_600_000_000  # qwen3.5:9b, as the installers say
_WHISPER_SIZES = {"MB": 10**6, "GB": 10**9}
_MODEL_TITLES = {
    "panns": "PANNs audio model",
    "visual": "CLIP and visual models",
    "voice": "Silero VAD",
}


def _model_entry(
    component: str, name: str, path: str | Path | None, size: int | None, command: str
) -> dict[str, Any]:
    return {
        "component": component,
        "name": name,
        "path": str(path) if path is not None else None,
        "size_bytes": size,
        "command": command,
        "status": "missing",
    }


def _ffmpeg_missing() -> dict[str, Any] | None:
    """The tested ffmpeg build, when this run has no ffmpeg or uses another one (not one chosen
    with ``CUTPOINT_FFMPEG`` / ``CUTPOINT_FFPROBE``, nor where there is no tested build)."""
    build = ffmpeg_build.build_for_here()
    if build is None or paths.env("FFMPEG") or paths.env("FFPROBE"):
        return None
    try:
        if ffmpeg_build.status()["status"] == "tested":
            return None
    except FFmpegNotFoundError:
        pass
    return _model_entry(
        "ffmpeg",
        f"ffmpeg {build.version} (the build Cutpoint is tested with)",
        ffmpeg_build.programs()[0],
        build.size,
        ffmpeg_build.SETUP_COMMAND,
    )


def _whisper_missing() -> dict[str, Any] | None:
    """The whisper model ``analyze`` picks here, when it is not in the Hugging Face cache."""
    from cutpoint import transcribe  # noqa: PLC0415 - imports faster-whisper

    try:
        name = transcribe.default_model()
        if transcribe.cached_model(name) is not None:
            return None
        from faster_whisper.utils import _MODELS  # noqa: PLC0415
        from huggingface_hub.constants import HF_HUB_CACHE  # noqa: PLC0415

        repo = name if "/" in name else _MODELS.get(name, name)
        path = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    except (ImportError, OSError):  # no faster-whisper or an unreadable cache: nothing to say
        return None
    size = None
    amount, _, unit = transcribe.MODEL_SIZES.get(name, "").partition(" ")
    if unit in _WHISPER_SIZES:
        size = int(float(amount) * _WHISPER_SIZES[unit])
    return _model_entry("whisper", f"Whisper {name}", path, size, transcribe.setup_command(name))


def _torch_models_missing() -> list[dict[str, Any]]:
    """One entry per ``cutpoint setup`` component (panns, visual, voice) with a model file
    missing: its first missing file, the missing files' sizes added. Full installs only."""
    from cutpoint.events import paths as event_paths  # noqa: PLC0415
    from cutpoint.events import setup  # noqa: PLC0415

    sizes = {
        event_paths.panns_ckpt(): setup.PANNS_CKPT_SIZE,
        event_paths.panns_labels(): setup.PANNS_LABELS_SIZE,
        event_paths.clip_weights(): _CLIP_SIZE,
        event_paths.detector_weights(): _DETECTOR_SIZE,
        event_paths.aesthetic_head(): setup.AESTHETIC_SIZE,
        event_paths.silero_vad(): event_paths.SILERO_SIZE,
    }
    by_component: dict[str, list[Path]] = {}
    for comp, path in event_paths.missing_files(["audio", "voice", "visual"]):
        by_component.setdefault(comp, []).append(path)
    return [
        _model_entry(
            comp,
            _MODEL_TITLES[comp],
            files[0],
            sum(sizes.get(f, 0) for f in files) or None,
            f"cutpoint setup --only {comp}",
        )
        for comp, files in by_component.items()
    ]


def _ollama_model() -> dict[str, Any] | None:
    """The Ollama vision model, when it is not pulled (``status`` ``missing``) or Ollama does not
    answer (``unreachable``). One short ``/api/tags`` request to the Ollama Cutpoint would use
    (``--ollama-url`` is not an option here; ``OLLAMA_HOST``, ``config.json``); None when a hosted
    Vision model is set, or the Ollama is on another machine without the Vision consent."""
    rater = _ollama_rater()
    return None if rater is None else _ollama_entry(rater)


def _ollama_rater(*, consented: bool = True) -> Any:
    """The :class:`~cutpoint.vision.VisionRater` of the Vision role when it is the Ollama this
    install may ask (on this machine, or on another one with the Vision consent); else None.
    ``consented`` False: also the Ollama on another machine without the consent (its
    ``consent_needed`` says so; nothing may be asked there)."""
    from cutpoint.vision import VisionRater  # noqa: PLC0415

    try:
        # a hosted Vision role: nothing to check here (building the rater would read its key)
        if get_config().vision_assistant.provider != "ollama":
            return None
        rater = VisionRater()
    except ValueError:  # a malformed setting, such as an Ollama URL
        return None
    return None if rater.via or (consented and rater.consent_needed) else rater


def _ollama_entry(rater: Any) -> dict[str, Any] | None:
    """:func:`_ollama_model` for ``rater``: one short ``/api/tags`` request."""
    from cutpoint.backends import ollama_get, same_model  # noqa: PLC0415

    size = _OLLAMA_MODEL_SIZE if rater.model == "qwen3.5:9b" else None
    entry = _model_entry("ollama", rater.model, rater.host, size, f"ollama pull {rater.model}")
    try:
        models = ollama_get(rater.url, "/api/tags", timeout=(1, 1)).get("models")
    except (requests.RequestException, ValueError):
        entry["status"] = "unreachable"
        return entry
    names = (
        [m.get("name") for m in models if isinstance(m, dict)] if isinstance(models, list) else []
    )
    return None if any(same_model(n, rater.model) for n in names) else entry


def ollama_vision_on() -> bool:
    """Whether ``config.json`` turns a use of the Ollama vision model on: ``vision_assistant``'s
    provider is Ollama and the per-moment rating (``vision`` true) or the detection's vision
    (``vision_detect``, on unless false) is on. Only those settings: a run's own flags
    (``--vision``, ``--no-vision-detect``, ``--ollama-url``) and whether its footage needs the
    vision model are not known here. A malformed ``config.json``: False. For cutpoint ui's
    missing-models banner, which offers the Ollama model only then (#1876)."""
    try:
        cfg = get_config()
    except ValueError:
        return False
    return cfg.vision_assistant.provider == "ollama" and (
        cfg.vision is True or cfg.vision_detect is not False
    )


def ollama_pull_url(model: str) -> str:
    """The Ollama URL (without its login) a pull of ``model`` from cutpoint ui's banner goes to:
    the Vision role's Ollama, while a run would use it (:func:`ollama_vision_on`), it answers
    and lacks ``model``. One short ``/api/tags`` request.

    Raises:
        ValueError: Why there is nothing to pull there (the text is for the user).
    """
    from cutpoint.assistant.providers import host_port  # noqa: PLC0415
    from cutpoint.backends import without_login  # noqa: PLC0415

    rater = _ollama_rater(consented=False) if ollama_vision_on() else None
    if rater is None:
        raise ValueError("Cutpoint does not use an Ollama vision model now: nothing to download")
    if rater.consent_needed:  # nothing goes there, not even the check
        raise ValueError(
            f"Ollama at {host_port(rater.url)} is not on this machine: allow vision requests to "
            "it in the Models tab (Vision role, Ollama with this URL) first"
        )
    if rater.model != model:
        raise ValueError(f"the Vision model is {rater.model} now, not {model}")
    entry = _ollama_entry(rater)
    if entry is None:
        raise ValueError(f"Ollama at {rater.host} already has {model}")
    if entry["status"] == "unreachable":
        raise ValueError(f"Ollama at {rater.host} does not answer")
    return without_login(rater.url)


def _pull_error(err: Exception, model: str, host: str, url: str) -> str:
    """What the banner's pull job says when the pull of ``model`` failed (never a login)."""
    from cutpoint.backends import OllamaPullError, strip_userinfo, with_login  # noqa: PLC0415

    said = strip_userinfo(str(err))
    if isinstance(err, OllamaPullError) and err.status in (401, 403):
        if with_login(url) != url:
            return f"Ollama at {host} refused its login (HTTP {err.status})"
        return (
            f"Ollama at {host} needs a login (HTTP {err.status}): give it in OLLAMA_HOST or "
            "ollama_url in config.json as http://user:password@host:port"
        )
    if isinstance(err, OllamaPullError):
        full = " (the disk of the machine Ollama runs on is full)" if "no space" in said else ""
        return f"Ollama at {host} could not download {model}: {said}{full}"
    return f"Ollama at {host} stopped answering during the download of {model}: {said}"


PULL_STATUS_CHARS = 80  # of Ollama's status text a pull job's step shows


def pull_ollama_model(model: str, url: str) -> int:
    """Pull ``model`` onto the Ollama at ``url`` (given without a login; the configured one is
    added, never printed): the job of cutpoint ui's banner (#1876). One ``pull`` step in
    PROGRESS lines: its ``pct`` the stream's ``completed``/``total`` of the largest layer seen
    (a smaller layer, the manifest and the digest check keep the last one; it never goes back
    and stays under 100 until Ollama says ``success``), its ``detail`` Ollama's ``status``
    text (:data:`PULL_STATUS_CHARS` at most); on a failure an ``ok: false`` envelope says why.
    The exit code: 0 once Ollama has it, else 1."""
    from cutpoint import backends, jsonout, progress  # noqa: PLC0415
    from cutpoint.assistant.providers import host_port  # noqa: PLC0415

    host = host_port(url)
    run = progress.Run(["pull"], active=True, observed=False)
    run.start("pull", f"Downloading {model} on {host}")
    shown: dict[str, float] = {"biggest": 0, "pct": 0}

    def seen(status: str, done: int | None, total: int | None) -> None:
        pct = None
        if total:
            shown["biggest"] = max(shown["biggest"], total)
        if done is not None and total and total >= shown["biggest"]:
            pct = shown["pct"] = max(shown["pct"], min(99.0, 100 * done / total))
        run.update(pct, " ".join(status.split())[:PULL_STATUS_CHARS] or None)

    try:
        backends.ollama_pull(url, model, seen)
    except (requests.RequestException, ValueError, backends.OllamaPullError) as err:
        message = _pull_error(err, model, host, url)
        run.fail(message)
        jsonout.emit_error("ollama pull", "ollama_pull_failed", message)
        return 1
    run.done(f"{model} is on {host}")
    return 0


def missing_models(edition: str) -> list[dict[str, Any]]:
    """The files this install can use and does not have, for ``missing_models``.

    One object per ``cutpoint setup`` component (``ffmpeg`` when another ffmpeg or none is in
    use, ``whisper``, and in a full install ``panns``,
    ``visual``, ``voice``) and for the Ollama vision model: ``component``, ``name``, ``path``
    (the first missing file; for Ollama its ``host:port``), ``size_bytes`` (download size,
    approximate unless setup checks it; None when not known), ``command`` (what fetches it) and
    ``status``: ``missing``, or ``unreachable`` for an Ollama that did not answer (it may have the
    model). OCR has no entry: its models ship in the ``events`` extra. Nothing is loaded or
    downloaded; the only network request is the short Ollama one.
    """
    out = [e for e in [_ffmpeg_missing(), _whisper_missing()] if e]
    if edition == "full":
        out += _torch_models_missing()
    if (ollama := _ollama_model()) is not None:
        out.append(ollama)
    return out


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
        "ffmpeg": _ffmpeg_status(),
        "gpu_vendors_present": vendors,
        "video_encoders": encoders,
        "active_video_encoder": active,
        "transcription": _transcription(),
        "torch": torch_info,
        "insta360_sdk": _insta360_sdk(vendors["nvidia"] or nvidia_driver),
        "missing_models": missing_models(extras.edition()),
    }


def _ffmpeg_status() -> dict[str, Any] | None:
    """:func:`cutpoint.ffmpeg_build.status`; None without ffmpeg (the CLI says so before)."""
    try:
        return ffmpeg_build.status()
    except FFmpegNotFoundError:
        return None


def _ffmpeg_lines(info: dict[str, Any]) -> list[str]:
    text = ffmpeg_build.describe(info)
    if info["status"] == "tested":
        return [f"{text}: the tested build"]
    if info["status"] == "none_for_this_system":
        return [f"{text}: not tested, there is no tested build for this system"]
    return [
        f"{text}: not the build Cutpoint is tested with ({info['expected']})",
        f"  {ffmpeg_build.how_to_fix(info)}",
    ]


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
        *(_ffmpeg_lines(data["ffmpeg"]) if data.get("ffmpeg") else []),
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
    # ffmpeg has its own line above
    missing = [m for m in data.get("missing_models") or [] if m.get("component") != "ffmpeg"]
    if not missing:
        lines.append("Models: none missing")
    for m in missing:
        n = m.get("size_bytes") or 0
        size = (
            (f", about {n / 1e9:.1f} GB" if n >= 10**9 else f", about {n / 1e6:.0f} MB")
            if n
            else ""
        )
        note = " (Ollama did not answer: it may have it)" if m["status"] == "unreachable" else ""
        lines.append(f"Model missing: {m['name']}{size}{note}; get it with: {m['command']}")
    return "\n".join(lines)
