"""faster-whisper transcription with CUDA library setup and CPU fallback."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib.util
import logging
import os
import re
import sys
import time
import unicodedata
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cutpoint import cache, memguard, state
from cutpoint.errors import LowMemoryError, is_out_of_memory
from cutpoint.events.text import split_unspaced
from cutpoint.extras import LITE, edition, install_hint
from cutpoint.ffmpeg_utils import pcm_float
from cutpoint.hub import quiet_hub_handler
from cutpoint.styles import LAUGHTER

logger = logging.getLogger(__name__)

Segment = dict[str, Any]  # {"start", "end", "text", "words": [{"start","end","word"}], ...}

_dll_dirs_added = False
_cpu_notice_logged = False
_torch_loaded = False


def _forget_cpu_notice() -> None:
    global _cpu_notice_logged
    _cpu_notice_logged = False


state.register(
    state.Entry(
        f"{__name__}._cpu_notice_logged", _forget_cpu_notice, lambda: int(_cpu_notice_logged)
    )
)

# Libraries ctranslate2 needs for CUDA inference (the 'gpu' extra's wheels or a CUDA
# 12 / cuDNN 9 install). cuDNN's front library alone is not enough: it loads the
# ops/cnn parts lazily, so probe those.
_CUDA_LIBS = {
    "win32": ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll"),
    "linux": ("libcublas.so.12", "libcublasLt.so.12", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"),
}


def _load_torch_first() -> None:
    """Windows: import torch, if installed, before ctranslate2 or the CUDA libraries load (once).

    torch bundles its own cuDNN; once the gpu extra's newer cuDNN is loaded, ``import torch``
    fails with WinError 127 (#215). The other order works, and whisper then runs on torch's
    cuDNN. Other platforms skip it (no clash; importing torch is slow). A broken torch must
    not break transcription.
    """
    global _torch_loaded
    if _torch_loaded:
        return
    _torch_loaded = True
    if sys.platform != "win32" or importlib.util.find_spec("torch") is None:
        return
    try:
        import torch  # noqa: F401, PLC0415 - optional and slow; only before the CUDA probe
    except Exception as err:  # noqa: BLE001 - any torch failure: transcribe without it
        logger.debug("Importing torch before ctranslate2 failed: %s", err)


def _add_cuda_dll_dirs() -> None:
    """Expose pip-installed cuBLAS/cuDNN libraries (nvidia-*-cu12 wheels) to ctranslate2."""
    global _dll_dirs_added
    if _dll_dirs_added:
        return
    _dll_dirs_added = True
    if sys.platform.startswith("linux"):
        _preload_cuda_libs()
    if sys.platform != "win32":
        return
    # LoadLibrary searches the current folder before PATH: a cublas64_12.dll in the footage
    # folder cutpoint runs from would be loaded (A643). An empty DLL directory drops it from
    # the plain search of the whole process (ctranslate2's lazy loads too) and adds no folder,
    # so what PATH and add_dll_directory find stays as it was.
    ctypes.windll.kernel32.SetDllDirectoryW("")
    for bin_dir in _nvidia_bin_dirs():
        os.add_dll_directory(str(bin_dir))
        # ctranslate2 loads some DLLs lazily via LoadLibrary, which uses PATH.
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def _nvidia_bin_dirs() -> list[Path]:
    """Windows: the ``bin`` folders of the pip-installed nvidia-*-cu12 wheels."""
    return [d for base in map(Path, sys.path) for d in sorted((base / "nvidia").glob("*/bin"))]


def _preload_cuda_libs() -> None:
    """Linux: load the wheels' cuBLAS/cuDNN globally (best effort, silent).

    ctranslate2 opens them by soname, and ``site-packages/nvidia/*/lib`` is not
    on the loader path; once loaded with ``RTLD_GLOBAL`` they resolve by soname.
    """
    libs = [
        lib
        for base in map(Path, sys.path)
        for pattern in ("*/lib/libcublas*.so.12", "*/lib/libcudnn*.so.9")
        for lib in sorted((base / "nvidia").glob(pattern))
    ]
    # Some depend on others (cuBLAS on cuBLASLt): retry until a pass loads nothing new.
    while libs:
        failed = []
        for lib in libs:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(lib)
        if len(failed) == len(libs):
            break
        libs = failed


def _missing_cuda_libs() -> list[str]:
    """CUDA libraries for whisper that cannot be loaded (searched like ctranslate2 does)."""
    missing = []
    for name in _CUDA_LIBS.get("linux" if sys.platform.startswith("linux") else sys.platform, ()):
        try:
            if sys.platform == "win32":
                # by name, as ctranslate2 loads them: winmode=0 is the plain LoadLibrary search
                # (PATH, with the wheels' bin folders put first by _add_cuda_dll_dirs; the
                # current folder dropped there). Never by absolute path: torch has loaded its
                # own copies of these names already, and a wheel's DLL loaded by path binds
                # to those and fails with WinError 127 (A643 review)
                ctypes.WinDLL(name, winmode=0)
            else:
                ctypes.CDLL(name)
        except OSError:
            missing.append(name)
    return missing


def cuda_available() -> bool:
    """True if ctranslate2 sees a CUDA device and the CUDA libraries for it load."""
    global _cpu_notice_logged
    _load_torch_first()
    _add_cuda_dll_dirs()
    try:
        import ctranslate2  # noqa: PLC0415 - after the DLL dirs are added

        if ctranslate2.get_cuda_device_count() == 0:
            return False
    except Exception:  # noqa: BLE001 - any import/driver issue means "no CUDA"
        return False
    missing = _missing_cuda_libs()
    if missing:
        if not _cpu_notice_logged:
            _cpu_notice_logged = True
            logger.info(
                "NVIDIA GPU found, but the CUDA libraries for whisper are not installed "
                "(%s); transcribing on the CPU. %s",
                ", ".join(missing),
                _cuda_libs_hint(),
            )
        return False
    return True


def load_wav(path: Path) -> Any:
    """Load a 16 kHz mono 16-bit WAV as float32 (bypasses PyAV decoding)."""
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != 16000 or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16 kHz mono 16-bit PCM")
        pcm = wf.readframes(wf.getnframes())
    return pcm_float(pcm)


def _cuda_libs_hint() -> str:
    """How to add the CUDA 12 cuBLAS / cuDNN 9 libraries (the 'gpu' extra)."""
    if edition() == "lite":
        return f"GPU transcription is {LITE}; to add the 'gpu' extra: {install_hint('gpu')}"
    return f"For GPU transcription add the 'gpu' extra: {install_hint('gpu')}"


# Approximate download size of faster-whisper's model names (their model.bin), for the
# first-use download line; other names and repo ids are logged without a size.
MODEL_SIZES = {
    "tiny": "75 MB",
    "tiny.en": "75 MB",
    "base": "145 MB",
    "base.en": "145 MB",
    "small": "480 MB",
    "small.en": "480 MB",
    "distil-small.en": "330 MB",
    "medium": "1.5 GB",
    "medium.en": "1.5 GB",
    "distil-medium.en": "790 MB",
    "large-v1": "3 GB",
    "large-v2": "3 GB",
    "large-v3": "3 GB",
    "large": "3 GB",
    "distil-large-v2": "1.5 GB",
    "distil-large-v3": "1.5 GB",
    "distil-large-v3.5": "1.5 GB",
    "large-v3-turbo": "1.6 GB",
    "turbo": "1.6 GB",
}


def default_model(device: str | None = None) -> str:
    """The whisper model used without ``--model``: medium on CUDA, small on the CPU
    (``device`` None: the one :func:`cuda_available` picks)."""
    if device is None:
        device = "cuda" if cuda_available() else "cpu"
    return "medium" if device == "cuda" else "small"


_CPU_DEFAULT = " (the CPU default without --model)"


def _sized(name: str) -> str:
    size = MODEL_SIZES.get(name)
    return f"Whisper {name} (~{size})" if size else f"Whisper {name}"


def setup_command(name: str) -> str:
    """The ``cutpoint setup`` command that downloads the whisper model ``name``."""
    if name == default_model():
        return "cutpoint setup --only whisper"
    return f"cutpoint setup --only whisper --whisper-model {name}"


def cached_model(name: str) -> str | None:
    """The folder of the whisper model ``name`` in the Hugging Face cache, or None when it is
    missing or incomplete there (no network)."""
    quiet_hub_handler()
    from faster_whisper.utils import download_model  # noqa: PLC0415
    from huggingface_hub.utils import LocalEntryNotFoundError  # noqa: PLC0415

    try:
        return download_model(name, local_files_only=True)
    except LocalEntryNotFoundError:
        return None


def fetch_model(name: str) -> str:
    """Download the whisper model ``name`` (a faster-whisper name or Hub repo id) into the
    Hugging Face cache, or check the cached copy; returns its folder. ``cutpoint setup``."""
    quiet_hub_handler()
    from faster_whisper.utils import download_model  # noqa: PLC0415

    logger.info("%s -> Hugging Face cache", _sized(name))
    path = download_model(name)
    logger.info("Whisper %s in %s", name, path)
    return path


def load_model(name: str, device: str, compute_type: str) -> Any:
    """``WhisperModel(name)`` from local files first: no Hub request when the model is cached
    (or ``name`` is a model folder).

    Only when huggingface_hub reports the model missing or incomplete in the cache
    (``LocalEntryNotFoundError``), it is downloaded once, as before, with an INFO line. Any
    other error (a corrupt model, a bad name) is raised as it is.

    Raises:
        ModelMissingError: The download found no connection (or offline mode is on); its text
            names the model and the ``cutpoint setup`` command, the library's text is at DEBUG.
    """
    quiet_hub_handler()
    from faster_whisper import WhisperModel  # noqa: PLC0415
    from huggingface_hub.utils import LocalEntryNotFoundError  # noqa: PLC0415

    try:
        return WhisperModel(name, device=device, compute_type=compute_type, local_files_only=True)
    except LocalEntryNotFoundError as err:
        logger.debug("whisper %s not cached: %s", name, err)
    logger.info(
        "Downloading %s on first use (%s fetches it ahead of time)",
        _sized(name),
        setup_command(name),
    )
    try:
        return WhisperModel(name, device=device, compute_type=compute_type)
    except LocalEntryNotFoundError as err:
        # The library also wraps an answer of the host (429, 5xx) in this error, from the
        # HTTP error: only a missing cause or no connection (offline mode, connect, timeout)
        # is "not downloaded"; any other cause is raised as it is.
        cause = err.__cause__
        if cause is not None and not isinstance(cause, _no_connection_errors()):
            raise
        logger.debug("whisper %s download failed: %s", name, err)
        text = _missing_text(name, offline=_hub_offline())
        raise ModelMissingError(text) from err


def _no_connection_errors() -> tuple[type[BaseException], ...]:
    """The causes huggingface_hub gives a ``LocalEntryNotFoundError`` when it found no
    connection: offline mode, a connect error or a timeout of its HTTP client. Each is imported
    here, only on the failure path, so a present model loads without them; one the installed
    huggingface_hub does not have is left out (that cause is then raised as it is)."""
    found: list[type[BaseException]] = []
    try:
        from huggingface_hub.errors import OfflineModeIsEnabled  # noqa: PLC0415

        found.append(OfflineModeIsEnabled)
    except ImportError:
        pass
    try:
        import httpx2  # noqa: PLC0415 - huggingface_hub's HTTP client, a transitive dependency

        found += [httpx2.ConnectError, httpx2.TimeoutException]
    except ImportError:
        pass
    return tuple(found)


def _hub_offline() -> bool:
    """Whether huggingface_hub's offline mode is on (``HF_HUB_OFFLINE``, ``TRANSFORMERS_OFFLINE``)."""
    from huggingface_hub import constants  # noqa: PLC0415

    return bool(getattr(constants, "HF_HUB_OFFLINE", False))


class ModelMissingError(FileNotFoundError):
    """The whisper model is not in the Hugging Face cache and could not be downloaded: a
    ``not_found`` error whose text names the model and the command that fetches it (#2181)."""


def _missing_text(name: str, *, offline: bool) -> str:
    """What a run says when whisper ``name`` is not downloaded and the download did not work."""
    command = f"`{setup_command(name)}`"
    if offline:
        return (
            f"{_sized(name)} is not downloaded and Hugging Face offline mode is on: "
            f"turn it off (HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE) and run {command}"
        )
    return (
        f"The download of {_sized(name)} failed (no connection to the model host): "
        f"{command} fetches it when online"
    )


# What Whisper writes for a sound that is not speech: "[Laughter]", "(laughs)", "*sighs*".
_MARKER_CORE = r"(?:\[[^\[\]]{1,40}\]|\([^()]{1,40}\)|\*[^*\s][^*]{0,38}\*)[.,!?]*"
_MARKER = re.compile(_MARKER_CORE)
_MARKER_TEXT = re.compile(rf"(?:(?<=\s)|^){_MARKER_CORE}(?=\s|$)")
# The tokens that open and close such a marker, which Whisper's default list suppresses.
_MARKER_SYMBOLS = ("[", "]", "(", ")", "*")


def suppressed(model: Any) -> list[int]:
    """The tokens Whisper may not write: faster-whisper's default list (``suppress_tokens=[-1]``:
    speaker tags, music notes, symbols) without the single tokens of ``[ ] ( ) *``, so a
    non-speech marker such as ``[laughter]`` can be written (:func:`split_markers` takes it out
    of the text). The default list when the model has no tokenizer to build this from."""
    try:
        from faster_whisper.tokenizer import Tokenizer  # noqa: PLC0415

        tok = Tokenizer(
            model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language="en"
        )
        keep = set()
        for sym in _MARKER_SYMBOLS:
            for text in (sym, " " + sym):
                ids = tok.encode(text)
                if len(ids) == 1:
                    keep.add(ids[0])
        return [t for t in tok.non_speech_tokens if t not in keep]
    except Exception as err:  # noqa: BLE001 - a model without a tokenizer: the default list
        logger.debug("whisper markers stay suppressed: %s", err)
        return [-1]


# The seed of the sampling faster-whisper falls back to when a 30 s window fails its quality
# check: the same recording gets the same transcript on every fresh analysis (#2081).
_SEED = 0
# ctranslate2 seeds a decoding thread's generator once, at its first draw, from the seed set
# then; the thread lives as long as the model. So Whisper is loaded again before each further
# recording it transcribes, for each to start from _SEED (False: the hand check of its cost).
_RELOAD_PER_RECORDING = True


def _seed_sampling() -> None:
    """``ctranslate2.set_random_seed(_SEED)``; a ctranslate2 that cannot be seeded leaves the
    sampling unseeded (a DEBUG line), never failing the transcription."""
    try:
        import ctranslate2  # noqa: PLC0415 - loaded with faster-whisper already

        ctranslate2.set_random_seed(_SEED)
    except (ImportError, AttributeError) as err:
        logger.debug("whisper sampling left unseeded: %s", err)


class Transcriber:
    """Lazily-loaded WhisperModel that falls back to CPU int8 on CUDA failure."""

    def __init__(self, model: str | None = None, language: str | None = None) -> None:
        self.device = "cuda" if cuda_available() else "cpu"
        self._want = self.device  # the device to load on; a VRAM shortage moves one load only
        self.explicit = model is not None  # --model: kept on the CPU too
        self.model_name = model or default_model(self.device)
        self.default_name = self.model_name  # before any CPU fallback
        self.language = language
        self._model: Any = None
        self._suppress: list[int] | None = None  # tokens left out of the text (:func:`suppressed`)
        self._decoded = False  # the loaded model has transcribed (:data:`_RELOAD_PER_RECORDING`)
        self._warned_kept = False
        self._upgrade: bool | None = None  # :meth:`upgrades_fallback`, asked once per run
        # why the model runs on the CPU: "memory" (the GPU short of VRAM) or "cuda_error"
        self.fallback_reason: str | None = None
        # sources whose transcript this run is a CPU fallback's (made or reused, #892)
        self.fallbacks: list[Path] = []

    def _cpu_model(self, name: str) -> str:
        """The model to run on the CPU instead of ``name``: ``--model`` as given; without it
        the CPU default (small) when it is downloaded already (never a download mid-run),
        else ``name`` (:meth:`_kept_on_cpu` says so)."""
        cpu = default_model("cpu")
        if self.explicit or name == cpu:
            return name
        try:
            return cpu if cached_model(cpu) is not None else name
        except (ImportError, OSError, ValueError):
            return name

    def _kept_on_cpu(self, name: str) -> None:
        """WARNING (once): Whisper ``name`` runs on the CPU as the CPU default is not there."""
        cpu = default_model("cpu")
        if self.explicit or name == cpu or self._warned_kept:
            return
        self._warned_kept = True
        logger.warning(
            "Whisper %s runs on the CPU, as the faster CPU model Whisper %s is not downloaded; "
            "`%s` gets it",
            name,
            cpu,
            setup_command(cpu),
        )

    def upgrades_fallback(self) -> bool:
        """Whether a CPU fallback's transcript of an earlier run, made as the GPU was short of
        memory, is transcribed again with the default (#892): without ``--model``, on CUDA, when
        the memory guard says the default fits on the GPU now. Asked once (the first such
        fallback found), no model loaded."""
        if self._upgrade is None:
            loaded = self._model is not None and self.device == "cuda"
            self._upgrade = (
                not self.explicit
                and self._want == "cuda"
                and (loaded or memguard.fits_gpu(memguard.whisper_need(self.default_name)))
            )
            if self._upgrade:
                logger.info(
                    "Whisper %s fits on the GPU now: transcribing again what a CPU fallback "
                    "of an earlier run transcribed with Whisper %s",
                    self.default_name,
                    default_model("cpu"),
                )
        return self._upgrade

    def load(self) -> Any:
        """Load the model now (the memory guard runs here), instead of at the first transcribe."""
        return self._load()

    def _load(self) -> Any:
        if self._decoded and _RELOAD_PER_RECORDING:
            # a fresh model for the next recording: its decoding thread is seeded anew (#2081);
            # the memory guard below runs again, as at the first load
            logger.debug("Reloading whisper %s for the next recording", self.model_name)
            self.close()
        if self._model is None:
            # the GPU short of memory (a game, OBS): Whisper runs on the CPU, without --model
            # as the CPU default (small) when it is downloaded
            # (on the CPU from the start or after a CUDA failure: the model already chosen)
            gpu = self._want == "cuda" and not self.explicit
            name = default_model("cuda") if gpu else self.model_name
            cpu = self._cpu_model(name) if self._want == "cuda" else name
            self.device = memguard.device_for(
                memguard.whisper_need(name),
                self._want,
                label=f"Whisper {name}",
                cpu_model=memguard.whisper_need(cpu),
                cpu_label=None if cpu == name else f"Whisper {cpu}{_CPU_DEFAULT}",
            )
            if self.device != self._want:
                self.fallback_reason = "memory"
                if cpu == name:
                    self._kept_on_cpu(name)
            self.model_name = name if self.device == self._want else cpu
            compute = "float16" if self.device == "cuda" else "int8"
            logger.info("Loading whisper %s on %s (%s)", self.model_name, self.device, compute)
            self._model = load_model(self.model_name, self.device, compute)  # local first
        return self._model

    def _fallback_to_cpu(self, err: Exception) -> None:
        cpu = self._cpu_model(self.model_name)
        switch = "" if cpu == self.model_name else f", with Whisper {cpu}{_CPU_DEFAULT}"
        text = str(err).lower()
        # cuBLAS says "ALLOC_FAILED" for a failed allocation: a memory shortage, not missing libraries
        oom = is_out_of_memory(err) or "alloc_failed" in text
        if not oom and any(k in text for k in ("cublas", "cudnn", "cudart", ".dll", ".so")):
            logger.warning(
                "CUDA libraries for whisper failed to load (%s); falling back to "
                "CPU int8%s (much slower). Make sure the 'gpu' extra is installed (%s) "
                "and the NVIDIA driver supports CUDA 12",
                err,
                switch,
                install_hint("gpu"),
            )
        else:
            logger.warning(
                "CUDA transcription failed (%s); falling back to CPU int8%s", err, switch
            )
        self.device = self._want = "cpu"  # a CUDA failure: on the CPU from now on
        # a failed allocation is a memory shortage: a later run with the GPU free tries again
        self.fallback_reason = "memory" if oom else "cuda_error"
        if cpu == self.model_name:
            self._kept_on_cpu(cpu)
        self.model_name = cpu
        self.close()

    def transcribe(
        self, wav: Path, on_progress: Callable[[float], None] | None = None
    ) -> list[Segment]:
        """Transcribe ``wav`` with word timestamps; ``on_progress`` gets the share of the
        audio transcribed so far (0-1) as each segment is decoded."""
        audio = load_wav(wav)  # a bad WAV is no CUDA failure: it raises here, not in the try
        try:
            return self._run(wav, audio, on_progress)
        except (RuntimeError, OSError) as err:
            if isinstance(err, LowMemoryError):  # the memory guard: no CPU fallback either
                raise
            # A model the Hub cannot give (offline, unknown repo) is not there on the CPU either
            if (
                self.device != "cuda"
                or isinstance(err, ModelMissingError)
                or type(err).__module__.startswith("huggingface_hub")
            ):
                self._raise_if_out_of_memory(err, wav)
                raise
            self._fallback_to_cpu(err)
        try:
            return self._run(wav, audio, on_progress)
        except RuntimeError as err:
            self._raise_if_out_of_memory(err, wav)
            raise

    def _raise_if_out_of_memory(self, err: Exception, wav: Path) -> None:
        """Whisper short of memory on the CPU (no fallback left) stops the run as
        ``low_memory``, resumable, not as a bug (#1498)."""
        if not isinstance(err, LowMemoryError):
            memguard.raise_if_out_of_memory(err, f"Whisper {self.model_name}", wav.name)

    def _run(
        self, wav: Path, audio: Any, on_progress: Callable[[float], None] | None = None
    ) -> list[Segment]:
        model = self._load()
        if self._suppress is None:
            self._suppress = suppressed(model)
        # before the call: the segments come from a generator that decodes as the loop below
        # draws them, and nothing else in the process samples with ctranslate2 meanwhile
        _seed_sampling()
        self._decoded = True  # a failed decode counts too: the next one gets a fresh model
        segments, info = model.transcribe(
            audio,
            language=self.language,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
            beam_size=5,
            suppress_tokens=list(self._suppress),  # a copy: faster-whisper extends the list
        )
        result: list[Segment] = []
        total = float(getattr(info, "duration", 0) or 0)
        t0, next_pct = time.perf_counter(), 10
        logger.info(
            "Transcribing %s (%.0fs audio, whisper %s/%s)",
            wav.name,
            total,
            self.model_name,
            self.device,
        )
        for seg in segments:  # generator: decoding happens here
            if total >= 600 and seg.end / total * 100 >= next_pct:
                pct = int(seg.end / total * 100)
                logger.info("  transcribe: %d%% (%.0fs elapsed)", pct, time.perf_counter() - t0)
                next_pct = (pct // 10 + 1) * 10
            if on_progress is not None and total > 0:
                on_progress(min(1.0, seg.end / total))
            result.append(
                {
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "text": seg.text.strip(),
                    "avg_logprob": round(float(seg.avg_logprob), 3),
                    "no_speech_prob": round(float(seg.no_speech_prob), 3),
                    "compression_ratio": round(float(seg.compression_ratio), 3),
                    "words": [
                        {
                            "start": round(w.start, 3),
                            "end": round(w.end, 3),
                            "word": w.word.strip(),
                            "probability": round(float(w.probability), 3),
                        }
                        for w in (seg.words or [])
                    ],
                }
            )
        return result

    def close(self) -> None:
        """Release the model (frees VRAM before e.g. the vision model loads)."""
        self._model = None
        self._suppress = None
        self._decoded = False
        gc.collect()


def fallback_marker(path: Path) -> Path:
    """``fallback-<transcript>.json`` next to the transcript ``path``: it was made by a CPU
    fallback without ``--model`` (:func:`record_transcript`)."""
    return path.with_name(f"fallback-{path.name}")


def _no_model(tr: Any) -> bool:
    return getattr(tr, "explicit", True) is False  # a Transcriber without --model


def cached_transcript(tr: Any, cdir: Path) -> Path | None:
    """The cached transcript in ``cdir`` the transcriber ``tr`` uses, or None: its model's and,
    without ``--model``, its first default's (sources cached before a CPU fallback); else the
    CPU default's only when :func:`record_transcript` marked it as a CPU fallback of that
    default (not one of an explicit ``--model small``, nor an unmarked older one), unless the
    GPU was short of memory then and the default fits on it now
    (:meth:`Transcriber.upgrades_fallback`, #892; a CUDA error's is kept, as is a marker
    without a reason)."""
    own = [transcript_name(tr.model_name, tr.language)]
    if _no_model(tr):
        own.append(transcript_name(tr.default_name, tr.language))
    for name in dict.fromkeys(own):
        if (cdir / name).is_file():
            return cdir / name
    if not _no_model(tr):
        return None
    path = cdir / transcript_name(default_model("cpu"), tr.language)
    mark = cache.load_json(fallback_marker(path))
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if (
        not isinstance(mark, dict)
        or mark.get("fallback_of") != tr.default_name
        or mark.get("size") != size
    ):
        return None
    return None if mark.get("reason") == "memory" and tr.upgrades_fallback() else path


def is_fallback(tr: Any, path: Path) -> bool:
    """Whether the transcript ``path`` that ``tr`` (without ``--model``) uses is a CPU
    fallback's (:func:`record_transcript` marked it)."""
    if not _no_model(tr):
        return False
    mark = cache.load_json(fallback_marker(path))
    return isinstance(mark, dict) and mark.get("fallback_of") == tr.default_name


def record_transcript(tr: Any, path: Path) -> None:
    """``tr`` just saved the transcript ``path``: mark it as a CPU fallback of its default
    (no ``--model``, another model ran), else drop a mark an earlier run left; the default
    without ``--model`` also removes the CPU fallback's transcript it replaces (#892)."""
    marker = fallback_marker(path)
    if _no_model(tr) and tr.model_name != tr.default_name:
        mark = {"fallback_of": tr.default_name, "size": path.stat().st_size}
        cache.save_json(marker, {**mark, "reason": getattr(tr, "fallback_reason", None)})
        return
    marker.unlink(missing_ok=True)
    if not _no_model(tr):
        return
    old = path.with_name(transcript_name(default_model("cpu"), tr.language))
    if old != path and fallback_marker(old).is_file():
        with contextlib.suppress(OSError):  # open elsewhere: unmarked, it is never reused
            fallback_marker(old).unlink()
            old.unlink()


def transcript_name(model: str, language: str | None = None) -> str:
    """Cache file name of a transcript: ``transcript-<model>.json`` when Whisper detected the
    language, ``transcript-<model>-<language>.json`` when ``language`` forced it (#371)."""
    return f"transcript-{model}-{language.lower()}.json" if language else f"transcript-{model}.json"


def flat_words(segments: list[Segment]) -> list[dict[str, Any]]:
    """Flatten segments into one chronological word list."""
    return [w for s in segments for w in s.get("words", [])]


def flat_markers(segments: list[Segment]) -> list[dict[str, Any]]:
    """The non-speech markers (:func:`split_markers`) of ``segments``, in time order."""
    return sorted((m for s in segments for m in s.get("markers", [])), key=lambda m: m["start"])


def _word_markers(words: list[dict[str, Any]]) -> list[tuple[int, int, str]]:
    """``(first, last, text)`` of each marker made of whole ``words`` (``[light laughter]``)."""
    text, at = "", []  # the words joined by spaces, and the word each character belongs to
    for i, w in enumerate(words):
        piece = str(w.get("word", "")).strip()
        at += [i] * (len(piece) + 1)
        text += piece + " "
    found = []
    for m in _MARKER.finditer(text):
        if (m.start() == 0 or text[m.start() - 1] == " ") and text[m.end()] == " ":
            found.append((at[m.start()], at[m.end() - 1], m.group(0)))
    return found


def shift_segments(segments: list[Segment], dt: float) -> list[Segment]:
    """Copies of ``segments`` with their times, their words' and their markers' moved by ``dt``
    seconds (the input is not changed)."""
    out = []
    for seg in segments:
        shifted = {
            **seg,
            "start": seg["start"] + dt,
            "end": seg["end"] + dt,
            "words": [
                {**w, "start": w["start"] + dt, "end": w["end"] + dt} for w in seg.get("words", [])
            ],
        }
        if seg.get("markers"):
            shifted["markers"] = [
                {**m, "start": m["start"] + dt, "end": m["end"] + dt} for m in seg["markers"]
            ]
        out.append(shifted)
    return out


def split_markers(segments: list[Segment]) -> list[Segment]:
    """``segments`` without Whisper's non-speech markers (``[Music]``, ``(laughs)``, ``*sighs*``).

    The markers leave the text and the words, so subtitles, captions, dialogue, the transcript
    and every speech check see speech only. Each marker is kept as ``{"start", "end", "text"}``
    in the ``markers`` of its segment; a segment left with nothing stays as a holder with empty
    ``text`` and no ``words`` (readers of segments skip it as speech), for :func:`flat_markers`
    (the laughter hits). Segments without markers are returned as they are, so it is safe to run
    it twice."""
    out: list[Segment] = []
    for seg in segments:
        words = seg.get("words") or []
        marks = _word_markers(words)
        text = " ".join(_MARKER_TEXT.sub(" ", seg.get("text", "")).split())
        if not words and text != seg.get("text", "").strip():  # a segment without word times
            marks = [(-1, -1, m.group(0)) for m in _MARKER_TEXT.finditer(seg.get("text", ""))]
        if not marks:
            out.append(seg)
            continue
        gone = {i for a, b, _ in marks for i in range(a, b + 1)}
        found = [
            {
                "start": words[a]["start"] if a >= 0 else seg["start"],
                "end": words[b]["end"] if b >= 0 else seg["end"],
                "text": t,
            }
            for a, b, t in marks
        ]
        left = [w for i, w in enumerate(words) if i not in gone]
        held = [*seg.get("markers", []), *found]
        if not text and not left:  # nothing spoken: an empty holder keeps the markers
            out.append({**seg, "text": "", "words": [], "markers": held})
            continue
        kept = {**seg, "text": text, "words": left, "markers": held}
        if left:  # the marker's time is no speech
            kept["start"], kept["end"] = left[0]["start"], left[-1]["end"]
        out.append(kept)
    return out


def _keep(c: str, extra: str) -> bool:
    """Whether a transcript character stays in a compared form: a letter, a digit or a
    combining mark of any script, or one of ``extra``."""
    return c.isalnum() or c in extra or unicodedata.category(c).startswith("M")


def _norm_token(word: str) -> str:
    """A transcript word or keyword as compared: its letters, digits and marks in any script
    (NFKC, case-folded) and a ``*``; ASCII gives a-z, 0-9 and ``*`` (#1095)."""
    if word.isascii():
        return re.sub(r"[^a-z0-9*]", "", word.lower())
    return "".join(c for c in unicodedata.normalize("NFKC", word).casefold() if _keep(c, "*"))


def keyword_hits(
    words: list[dict[str, Any]], patterns: dict[str, float], *, once: bool = False
) -> list[tuple[float, float, str]]:
    """Find (time, weight, phrase) matches; ``*`` suffix = prefix match. ``once``: a word that
    several patterns match (``haha`` for ``haha*`` and ``hah*``) counts once, for the strongest,
    also when they start at different characters of it ("击杀" and "杀" in "击杀了").

    Each character of a script written without spaces (Han, Kana, Thai, Lao, Khmer, Myanmar)
    is a word of its own in the transcript and the patterns (:func:`_tokens`), so "击杀" is
    found in "击杀了" as two characters in a row: one hit, at the time of the word it starts in.
    """
    compiled: dict[tuple[str, ...], tuple[float, str]] = {}
    for phrase, weight in patterns.items():
        parts = tuple(t for p in phrase.split() for t in _tokens(p))
        if not parts or any(p in ("", "*") for p in parts):
            continue  # a word with no letters or digits would match any word
        compiled[parts] = (weight, phrase.rstrip("*"))
    toks: list[str] = []
    at: list[int] = []  # the transcript word of each token
    ends: list[int] = []  # the last token of that word
    for k, w in enumerate(words):
        pieces = _tokens(w["word"])
        toks += pieces
        at += [k] * len(pieces)
        ends += [len(toks) - 1] * len(pieces)
    hits = []
    inside = -1  # with ``once``: the last token of the word the last hit was found in
    for i in range(len(toks)):
        if once and i <= inside:
            continue
        found = []
        for parts, (weight, phrase) in compiled.items():
            if i + len(parts) > len(toks):
                continue
            if all(
                toks[i + j].startswith(p[:-1]) if p.endswith("*") else toks[i + j] == p
                for j, p in enumerate(parts)
            ):
                found.append((float(words[at[i]]["start"]), weight, phrase))
        if once and found:
            hits.append(max(found, key=lambda h: h[1]))
            inside = ends[i]
        else:
            hits += found
    return hits


def _tokens(word: str) -> list[str]:
    """The compared tokens of a transcript word or keyword word (:func:`_norm_token`): one, or
    for a word with characters of a script written without spaces each of those characters with
    its marks (:func:`~cutpoint.events.text.split_unspaced`; "击杀了" is "击", "杀", "了"). A
    keyword's ``*`` stays with its last token ("击杀*" is "击", "杀*")."""
    tok = _norm_token(word)
    if tok.isascii():
        return [tok]
    star = "*" if tok.endswith("*") else ""
    pieces = split_unspaced(tok.rstrip("*")).split()
    if not pieces:
        return [tok]
    return [*pieces[:-1], pieces[-1] + star]


# What counts as laughter in a transcript. Two kinds of evidence, kept apart on purpose:
# - the interjections of styles.LAUGHTER (haha, hah, hehe, lol, lmao, dying, "i'm dead"), and
# - Whisper's non-speech markers for laughing: "[laughter]", "(laughs)", "*laughing*",
#   "[light laughter]". The brackets (or asterisks) are required, and the marker stems
#   (laugh, giggl, chuckl, chortl, snicker, guffaw) count only inside them.
# The plain spoken word "laugh" ("laughing") is no laughter_hits hit (it is said in normal talk
# and is no transcript signal), but is_laugh counts it by default (spoken_laugh=True): a clip
# tail or a boundary still waits for a laugh written out after the last word.
# (Audio evidence is another signal: events.scoring.heard_laughter.)
_LAUGH_STEM = r"(?:laugh|giggl|chuckl|chortl|snicker|guffaw)"
_LAUGH_MARKER = re.compile(
    rf"\[[^\[\]()*]{{0,30}}?\b{_LAUGH_STEM}\w*[^\[\]()*]{{0,30}}\]"
    rf"|\([^\[\]()*]{{0,30}}?\b{_LAUGH_STEM}\w*[^\[\]()*]{{0,30}}\)"
    rf"|\*{_LAUGH_STEM}\w*\*",
    re.IGNORECASE,
)
_LAUGH_STEMS = tuple(p.rstrip("*") for p in LAUGHTER)  # the interjections, as word stems
_LAUGH_STEMS_SPOKEN = (*_LAUGH_STEMS, "laugh")


def laughter_hits(
    words: list[dict[str, Any]], markers: list[dict[str, Any]] | None = None
) -> list[tuple[float, float, str]]:
    """Find the (time, weight, phrase) laughter hits of the transcript ``words``: the
    interjections of :data:`~cutpoint.styles.LAUGHTER` (haha, lol) and Whisper's non-speech
    markers for laughing (``[laughter]``, ``(laughs)``, ``*laughing*``; weight 1, the phrase is
    the text inside the brackets), found among the ``words`` and in ``markers``
    (:func:`flat_markers`: the markers taken out of the words). The spoken word "laughter" or
    "laugh" is not a hit (unlike :func:`is_laugh`'s default)."""
    hits = keyword_hits(words, LAUGHTER, once=True)
    text, at = "", []  # the words joined by spaces, and the word each character belongs to
    for i, w in enumerate(words):
        piece = str(w["word"]).strip()
        at += [i] * (len(piece) + 1)
        text += piece + " "
    for m in _LAUGH_MARKER.finditer(text):
        phrase = m.group(0)[1:-1].strip().lower()
        hits.append((float(words[at[m.start()]]["start"]), 1.0, phrase))
    for mark in markers or []:
        if m := _LAUGH_MARKER.search(str(mark["text"])):
            hits.append((float(mark["start"]), 1.0, m.group(0)[1:-1].strip().lower()))
    return sorted(hits, key=lambda h: h[0])


def is_laugh(word: str, *, spoken_laugh: bool = True) -> bool:
    """Whether a transcript word starts with a laughter stem (:data:`cutpoint.styles.LAUGHTER`).
    ``spoken_laugh``: the plain word "laugh" ("laughing", "laughs") counts too, which
    :func:`laughter_hits` never counts."""
    tok = "".join(ch for ch in word.lower() if ch.isalnum())
    stems = _LAUGH_STEMS_SPOKEN if spoken_laugh else _LAUGH_STEMS
    return bool(tok) and tok.startswith(stems)


# Thresholds for dropping likely hallucinations (see filter_hallucinations).
MIN_AVG_LOGPROB = -1.2
NO_SPEECH_PROB = 0.6
NO_SPEECH_LOGPROB = -0.7
MAX_COMPRESSION = 2.4
_SHORT_PHRASE_WORDS = 3
_EXCITED_REPEAT_WORDS = 8  # "No! No! No! No!" is speech; a loop of more words is not


def _norm_text(text: str) -> str:
    """A segment's text as compared: its letters, digits and marks in any script (NFKC,
    case-folded), apostrophes and spaces, every other run of characters a space (#1095)."""
    if text.isascii():
        return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).strip()
    out: list[str] = []
    for c in unicodedata.normalize("NFKC", text).casefold():
        if _keep(c, "' "):
            out.append(c)
        elif not out or out[-1] != "\0":
            out.append("\0")  # a run of other characters is one space, as for ASCII
    return "".join(out).replace("\0", " ").strip()


def _is_repeat_loop(text: str) -> bool:
    """True for text that is one short phrase repeated; a one-word burst of
    at most :data:`_EXCITED_REPEAT_WORDS` words such as "No! No! No! No!" or
    "Go! Go! Go! Go!" is excited speech and stays."""
    toks = _norm_text(text).split()
    for unit in range(1, _SHORT_PHRASE_WORDS + 1):
        if unit == 1 and len(toks) <= _EXCITED_REPEAT_WORDS:
            continue
        reps = len(toks) // unit
        if reps >= 4 and len(toks) % unit == 0 and toks == toks[:unit] * reps:
            return True
    return False


def filter_hallucinations(segments: list[Segment]) -> tuple[list[Segment], int]:
    """Drop transcript segments that look like whisper hallucinations.

    A segment is dropped when it:
      * is one short phrase (<= 3 words) repeated 4+ times inside the segment (a
        one-word burst of up to 8 words such as "No! No! No! No!" is kept);
      * repeats the previous segment's short text for the 3rd+ time in a row
        (the first two of such a run are kept);
      * has ``avg_logprob`` below ``MIN_AVG_LOGPROB``, or ``no_speech_prob``
        above ``NO_SPEECH_PROB`` together with ``avg_logprob`` below
        ``NO_SPEECH_LOGPROB``, or ``compression_ratio`` above
        ``MAX_COMPRESSION`` (only for transcripts that stored these fields;
        older cached transcripts get the repetition checks only).

    Returns:
        The kept segments and the number dropped.
    """
    verdicts = hallucination_verdicts(segments)
    kept = [seg for seg, why in zip(segments, verdicts, strict=True) if why is None]
    return kept, len(segments) - len(kept)


def hallucination_verdicts(segments: list[Segment]) -> list[str | None]:
    """Why :func:`filter_hallucinations` drops each of ``segments``: ``"repeat"`` (a repeated
    short phrase, or the same short text 3+ times in a row), ``"score"`` (its logprob,
    no-speech or compression fields) or None (kept)."""
    out: list[str | None] = []
    run_text, run_len = "", 0
    for seg in segments:
        text = _norm_text(seg.get("text", ""))
        short = 0 < len(text.split()) <= _SHORT_PHRASE_WORDS
        run_len = run_len + 1 if short and text == run_text else 1
        run_text = text
        logprob = seg.get("avg_logprob")
        no_speech = seg.get("no_speech_prob")
        compression = seg.get("compression_ratio")
        if _is_repeat_loop(seg.get("text", "")) or (short and run_len >= 3):
            out.append("repeat")
        elif (
            logprob is not None
            and (
                logprob < MIN_AVG_LOGPROB
                or (
                    no_speech is not None
                    and no_speech > NO_SPEECH_PROB
                    and logprob < NO_SPEECH_LOGPROB
                )
            )
        ) or (compression is not None and compression > MAX_COMPRESSION):
            out.append("score")
        else:
            out.append(None)
    return out


_SILENCE_MARKERS = ("silence", "pause", "blankaudio", "nospeech", "quiet")


def is_silence_marker(text: str) -> bool:
    """Whether a marker's text (``[silence]``, ``(pause)``, ``[BLANK_AUDIO]``) says nothing was
    heard."""
    inner = _norm_text(re.sub(r"[\[\]()*_]", " ", text)).replace(" ", "")
    return inner in _SILENCE_MARKERS


def is_laugh_marker(text: str) -> bool:
    """Whether a marker's text is one for laughing (``[laughter]``, ``(laughs)``)."""
    return _LAUGH_MARKER.search(text) is not None
