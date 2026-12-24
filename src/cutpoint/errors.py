"""Exceptions shared across cutpoint (stdlib only, so any module can import them cheaply)."""

from __future__ import annotations

import re
from typing import Literal

# An error text of a failed allocation: torch ("CUDA out of memory"), onnxruntime
# ("Failed to allocate memory"), OpenCV ("Insufficient memory"), C++ (std::bad_alloc).
OOM_RE = re.compile(
    r"out of memory|insufficient memory|(?:unable|failed) to allocate|bad[ _]alloc", re.I
)


def is_out_of_memory(err: BaseException) -> bool:
    """Whether ``err`` is a failed allocation: :class:`MemoryError` or an :data:`OOM_RE` text."""
    return isinstance(err, MemoryError) or bool(OOM_RE.search(str(err)))


class FFmpegError(RuntimeError):
    """Raised when ffmpeg/ffprobe is missing or a command fails."""


class FFmpegNotFoundError(FFmpegError):
    """Raised when the ffmpeg or ffprobe executable cannot be found."""


class FFmpegStalled(FFmpegError):
    """A :func:`run` child was killed by its :class:`Watch`: ``kind`` "stall" (no sign of life
    for ``seconds``) or "cap" (it ran ``seconds``, the cap). ``final``: not to be retried (the
    child did not end after the kill, or the caller's retry stalled too). ``code``: the
    ``--json`` ``error.code`` the caller gives a final stall (``jsonout.error_code`` reads it;
    none: ``export_stalled`` for a final one)."""

    kind: Literal["stall", "cap"]
    seconds: float
    final: bool
    code: str | None

    def __init__(
        self,
        message: str,
        *,
        kind: Literal["stall", "cap"],
        seconds: float,
        final: bool = False,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind, self.seconds, self.final, self.code = kind, seconds, final, code


class EncoderUnavailableError(FFmpegError):
    """A video encoder the user asked for cannot encode on this machine."""


class FolderBusyError(RuntimeError):
    """Another cutpoint run holds the lock of the folder (see
    :func:`cutpoint.folders.swap_lock`)."""


class LowMemoryError(RuntimeError):
    """Not enough free memory to load a model, also after freeing cached ones
    (:mod:`cutpoint.memguard`); ``cutpoint resume`` continues the run. ``args[1]``, when
    given: what is short (``"1.2 GB RAM free, 3.5 GB needed"``); ``str()`` is the message."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class LowVramError(LowMemoryError):
    """:class:`LowMemoryError` where the GPU's memory alone is short: Whisper, PANNs and the
    crash check's CLIP run on the CPU instead (:func:`cutpoint.memguard.device_for`); the
    visual models stop the run."""


class NeedsAnalyzeError(RuntimeError):
    """A re-rank (:mod:`cutpoint.rerank`) needs features the project's caches do not hold, so
    ``analyze`` has to run with the style. ``missing``: what is missing (each with ``feature``,
    ``detail`` and ``source``); ``command``: the command that analyzes the project with the
    style."""

    def __init__(self, message: str, missing: list[dict[str, str | None]], command: str) -> None:
        super().__init__(message)
        self.missing = missing
        self.command = command


class StaleRankingError(RuntimeError):
    """A re-rank was to replace a ``highlights.json`` that changed since it was previewed (an
    analysis or another re-rank ran meanwhile): ``cutpoint ui``'s apply, nothing written."""


class StaleSequenceError(RuntimeError):
    """``cutpoint sequence apply --base KEY``: the sequence or ``highlights.json`` changed since
    ``KEY`` was read (the page or another run saved meanwhile); nothing written."""


class UserError(RuntimeError):
    """A condition the user fixes as the message says (a port in use, an unreadable record, a
    model file that cannot be loaded): the CLI logs it as one ERROR line, not as a bug (#1498)."""


class DownloadError(UserError):
    """A model download failed: a sha256 or size mismatch, or every mirror failed."""
