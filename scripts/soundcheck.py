"""Development tool for #1978: compare a recording's sound files (:mod:`cutpoint.sound`) with
what ffmpeg's readers make of its sound, and with the analysis WAV made from them. Not part of
the package.

Usage::

    uv run python scripts/soundcheck.py D:/Videos/rec.ts
    uv run python scripts/soundcheck.py D:/Videos/rec.ts --remake --json

The sound files are made first when they are missing (``--remake``: always). Then each reader
runs on its own, each step in a fresh Python process, so its wall time and peak memory
(``ru_maxrss`` of the process and of the ffmpeg it ran; n/a on Windows) are its own:

- ``extract_tracks``: each track as a 16 kHz mono WAV, whole;
- ``extract_audio``: the analysis WAV, every track mixed (compared with the sum of the files);
- ``analysis``: the analysis WAV as ``analyze`` makes it from the sound files
  (:func:`cutpoint.sound.write_mix` of every track; compared with the sum of the files);
- ``decode_pcm`` (each track) and ``read_pcm_window`` (the mix) of :data:`WINDOW_S` at the
  seek points (on a 10 ms grid): just after the start, just after each track's end, and at 1/4,
  1/2 and 3/4;
- ``decode_tracks`` of every track at just after the start, just after the earliest end and
  the middle.

The ffmpeg readers run with ``CUTPOINT_SOUND_FILES=0``, as they read the sound files otherwise.
All at 16 kHz mono, on ffmpeg's clock (``-ss`` counts from the container's start,
ffprobe's ``start_time``; the files' clock counts from the earliest start in the timing map:
``origin_vs_fstart_ms`` is the difference, taken out before comparing). Per comparison:
``offset_ms`` (cross-correlation: how much later the reader has the sound than the files),
``start_ms``/``end_ms`` (where the sound starts and ends, reader minus files), ``residual_db``
(what is left after that offset and the best gain, relative to the reader's sound),
``level_db`` (the reader's RMS over the span against the files', dB), ``gain`` (the best-fit gain;
``gain_ok`` false when the residual is above :data:`RESIDUAL_OK_DB`: the sound does not line up
well enough for the fit to mean a level, e.g. local offsets around timestamp corrections),
``mismatch_s`` and ``mismatch`` (spans where one has sound and the other silence), errors, wall
time and peak memory. The verdict is ``agree`` when every comparison is within
:data:`OFFSET_OK_MS`, :data:`RESIDUAL_OK_DB` and :data:`MISMATCH_OK_S`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SR = 16000
WINDOW_S = 5.0  # what a windowed read reads
LAG_S = 1.0  # the cross-correlation looks this far each way
PEAK_TIE = 0.99
XCORR_WINDOWS = 8  # spread over a whole-track comparison, each XCORR_S long
XCORR_S = 20.0
CHUNK_S = 60.0  # a whole-track comparison reads this much at a time
BLOCK_S = 0.1  # silence is judged per block
SILENT_RMS = 1e-4  # about -80 dBFS
OFFSET_OK_MS = 25.0
RESIDUAL_OK_DB = -20.0
MISMATCH_OK_S = 0.2
LISTED = 20  # mismatch spans listed per comparison


# --- one step, in its own process --------------------------------------------------------------


def _peak_mb() -> dict[str, float | None]:
    """Peak memory (MB) of this process and of the children it waited for; None on Windows."""
    try:
        import resource  # noqa: PLC0415 - not on Windows
    except ImportError:
        return {"self_mb": None, "children_mb": None}
    unit = 1 / 1024 / 1024 if sys.platform == "darwin" else 1 / 1024  # bytes on macOS, else KB
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * unit
    return {"self_mb": round(own, 1), "children_mb": round(children, 1)}


def _do_step(name: str, src: Path, out: Path, args: dict[str, Any]) -> dict[str, Any]:
    """Run step ``name`` on ``src``; its samples (16 kHz mono int16, rows per track) go to
    ``out`` (``.npy``)."""
    import os  # noqa: PLC0415

    if name not in ("sound", "analysis"):
        os.environ["CUTPOINT_SOUND_FILES"] = "0"  # ffmpeg's readers, not the files
    from cutpoint import sound  # noqa: PLC0415
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import (  # noqa: PLC0415
        decode_pcm,
        decode_tracks,
        extract_audio,
        extract_tracks,
        probe,
        read_pcm_window,
        ts_clock,
    )

    io = remap_source(src)
    info = probe(io)
    result: dict[str, Any] = {}
    if name == "sound":
        files = sound.ensure(src)
        result["made"] = files is not None
    elif name == "extract_tracks":
        dsts = {i: out.with_name(f"{out.stem}.{i}.wav") for i in range(info.audio_streams)}
        extract_tracks(io, dsts, info)
        result["wavs"] = {str(i): str(p) for i, p in dsts.items()}
    elif name == "extract_audio":
        wav = out.with_suffix(".wav")
        extract_audio(io, wav, info, tracks=list(range(info.audio_streams)))
        result["wavs"] = {"mix": str(wav)}
    elif name == "analysis":
        clocked = sound.usable(src, info)
        if clocked is None:
            raise ValueError("the sound files cannot be read (see the log)")
        wav = out.with_suffix(".wav")
        sound.write_mix(clocked, range(info.audio_streams), wav)
        result["wavs"] = {"mix": str(wav)}
    elif name == "decode_pcm":
        pcm = decode_pcm(io, sr=SR, start=args["t0"], duration=WINDOW_S, tracks=[args["track"]],
                         video=ts_clock(info))  # fmt: skip
        np.save(out, np.asarray(pcm, "<i2").reshape(1, -1))
    elif name == "read_pcm_window":
        pcm = read_pcm_window(io, info, args["t0"], args["t0"] + WINDOW_S)
        np.save(out, np.frombuffer(pcm, "<i2").reshape(1, -1))
    elif name == "decode_tracks":
        rows = decode_tracks(io, info.audio_streams, sr=SR, start=args["t0"], duration=WINDOW_S)
        np.save(out, rows)
    else:
        raise ValueError(f"unknown step {name}")
    return result


def _child(argv: list[str]) -> int:
    """``_step <name> <src> <out> <args json>``: run one step, print its record as JSON."""
    name, src, out, args = argv[0], Path(argv[1]), Path(argv[2]), json.loads(argv[3])
    t0 = time.perf_counter()
    try:
        record = _do_step(name, src, out, args)
        record["error"] = None
    except Exception as err:  # noqa: BLE001 - the record says what failed
        record = {"error": f"{type(err).__name__}: {err}"}
    record["wall_s"] = round(time.perf_counter() - t0, 3)
    record |= _peak_mb()
    print(json.dumps(record))
    return 0


# Starts each step. On Linux a process keeps the peak memory of the one it was started from
# (``ru_maxrss`` survives fork and exec), so the steps are started by this small process, not
# by the report, which grows as it compares.
_LAUNCHER = """import json, subprocess, sys
for line in sys.stdin:
    p = subprocess.run(json.loads(line), capture_output=True, text=True, encoding="utf-8",
                       errors="replace", check=False)
    print(json.dumps([p.returncode, p.stdout, p.stderr]), flush=True)
"""


class _Launcher:
    """The process that starts the steps (:data:`_LAUNCHER`), started on first use."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen[str] | None = None

    def run(self, args: list[str]) -> tuple[int, str, str]:
        if self.proc is None:
            self.proc = subprocess.Popen(
                [sys.executable, "-c", _LAUNCHER], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, text=True, encoding="utf-8",
            )  # fmt: skip
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(args) + "\n")
        self.proc.stdin.flush()
        code, out, err = json.loads(self.proc.stdout.readline())
        return code, out, err

    def close(self) -> None:
        if self.proc is not None:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
            self.proc.wait()
            self.proc = None


_LAUNCHED = _Launcher()


def run_step(name: str, src: Path, out: Path, **args: Any) -> dict[str, Any]:
    """Run step ``name`` in a fresh Python process; its record."""
    code, stdout, stderr = _LAUNCHED.run(
        [sys.executable, str(Path(__file__).resolve()), "_step", name, str(src), str(out),
         json.dumps(args)]
    )  # fmt: skip
    lines = stdout.strip().splitlines()
    try:
        record = json.loads(lines[-1])
    except (IndexError, ValueError):
        record = {"error": f"exit {code}: {stderr.strip()[-500:]}"}
    record["peak_mb"] = max(
        (record.get(k) for k in ("self_mb", "children_mb") if record.get(k) is not None),
        default=None,
    )
    return record


# --- comparing ---------------------------------------------------------------------------------


def _wav_reader(path: Path) -> Callable[[float, float], np.ndarray]:
    """A reader of ``[t0, t1)`` of a 16-bit WAV as float32 (zeros outside it)."""

    def read(t0: float, t1: float) -> np.ndarray:
        n = max(round((t1 - t0) * SR), 0)
        out = np.zeros(n, np.float32)
        with wave.open(str(path), "rb") as w:
            frames, rate = w.getnframes(), w.getframerate()
            first = round(t0 * rate)
            lo, hi = max(first, 0), min(first + n, frames)
            if hi > lo:
                w.setpos(lo)
                got = np.frombuffer(w.readframes(hi - lo), "<i2").astype(np.float32) / 32768
                out[lo - first : lo - first + len(got)] = got
        return out

    return read


def _array_reader(row: np.ndarray, t_start: float) -> Callable[[float, float], np.ndarray]:
    """A reader of int16 samples starting at ``t_start``, as :func:`_wav_reader`."""

    def read(t0: float, t1: float) -> np.ndarray:
        n = max(round((t1 - t0) * SR), 0)
        out = np.zeros(n, np.float32)
        first = round((t0 - t_start) * SR)
        lo, hi = max(first, 0), min(first + n, len(row))
        if hi > lo:
            out[lo - first : hi - first] = row[lo:hi].astype(np.float32) / 32768
        return out

    return read


def _lag(ours: np.ndarray, theirs: np.ndarray, pad: int) -> int | None:
    """How many samples later ``theirs`` has the sound than ``ours`` (``ours`` read ``pad``
    samples wider each side); None when either is silent over the same span. Of peaks within
    :data:`PEAK_TIE` of the highest the smallest lag wins (a steady tone has one each period)."""
    if _rms(theirs) < SILENT_RMS or _rms(ours[pad : len(ours) - pad]) < SILENT_RMS:
        return None
    n = len(ours) + len(theirs)
    size = 1 << (n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(ours, size) * np.conj(np.fft.rfft(theirs, size)), size)
    corr = corr[: 2 * pad + 1]  # corr[k]: ours[i + k] against theirs[i]
    near = np.flatnonzero(corr >= PEAK_TIE * corr.max())
    return pad - int(near[np.argmin(np.abs(near - pad))])


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def compare(
    ours: Callable[[float, float], np.ndarray],
    theirs: Callable[[float, float], np.ndarray],
    t0: float,
    t1: float,
) -> dict[str, Any]:
    """Compare two readers over ``[t0, t1)`` of ffmpeg's clock, a chunk at a time."""
    span = t1 - t0
    pad = round(LAG_S * SR)
    lags = []
    count = max(1, min(XCORR_WINDOWS, int(span // XCORR_S)))
    for k in range(count):
        w0 = t0 + (span - min(XCORR_S, span)) * (k + 0.5) / count
        w1 = w0 + min(XCORR_S, span)
        lag = _lag(ours(w0 - LAG_S, w1 + LAG_S), theirs(w0, w1), pad)
        if lag is not None:
            lags.append(lag)
    shift = round(float(np.median(lags))) if lags else 0
    sab = saa = sbb = 0.0
    loud_ours: list[bool] = []
    loud_theirs: list[bool] = []
    block = round(BLOCK_S * SR)
    at = t0
    while at < t1:
        end = min(at + CHUNK_S, t1)
        b = theirs(at, end)
        a = ours(at - shift / SR, at - shift / SR + len(b) / SR)[: len(b)]
        sab += float(np.dot(a, b))
        saa += float(np.dot(a, a))
        sbb += float(np.dot(b, b))
        for x, loud in ((a, loud_ours), (b, loud_theirs)):
            whole = len(x) // block * block
            blocks = x[:whole].reshape(-1, block) if whole else np.zeros((0, block))
            loud.extend((np.sqrt(np.mean(np.square(blocks), axis=1)) >= SILENT_RMS).tolist())
        at = end
    gain = sab / saa if saa else 0.0
    left = max(sbb - gain * sab, 0.0)
    residual = 10 * math.log10(left / sbb) if sbb and left else (-math.inf if sbb else None)
    # the level: the whole span's RMS, reader against files; the fitted gain only counts when
    # the sound lines up well enough after the offset (the residual within RESIDUAL_OK_DB): a
    # local misalignment (timestamp corrections) lowers the fit, not the loudness
    level = 10 * math.log10(sbb / saa) if saa and sbb else None
    gain_ok = residual is not None and residual <= RESIDUAL_OK_DB
    spans = _mismatch(loud_ours, loud_theirs, t0)

    def first_last(loud: list[bool]) -> tuple[float | None, float | None]:
        idx = [i for i, v in enumerate(loud) if v]
        return (t0 + idx[0] * BLOCK_S, t0 + (idx[-1] + 1) * BLOCK_S) if idx else (None, None)

    (s_o, e_o), (s_t, e_t) = first_last(loud_ours), first_last(loud_theirs)
    return {
        "offset_ms": round(shift / SR * 1000, 2) if lags else None,
        "start_ms": _diff_ms(s_t, s_o),
        "end_ms": _diff_ms(e_t, e_o),
        "residual_db": None if residual is None else round(max(residual, -120.0), 1),
        "level_db": None if level is None else round(level, 3),
        "gain": round(gain, 4),
        "gain_ok": gain_ok,
        "mismatch_s": round(sum(b - a for a, b in spans), 2),
        "mismatch": [[round(a, 2), round(b, 2)] for a, b in spans[:LISTED]],
    }


def _diff_ms(theirs: float | None, ours: float | None) -> float | None:
    return None if theirs is None or ours is None else round((theirs - ours) * 1000, 1)


def _mismatch(ours: list[bool], theirs: list[bool], t0: float) -> list[tuple[float, float]]:
    """Spans (s) where one reader has sound and the other none, at least two blocks long."""
    spans: list[tuple[float, float]] = []
    start = None
    for i, (a, b) in enumerate([*zip(ours, theirs, strict=False), (False, False)]):
        if a != b and start is None:
            start = i
        elif a == b and start is not None:
            if i - start >= 2:
                spans.append((t0 + start * BLOCK_S, t0 + i * BLOCK_S))
            start = None
    return spans


def _ok(row: dict[str, Any]) -> bool:
    if row.get("error"):
        return False
    offset, residual = row.get("offset_ms"), row.get("residual_db")
    return (
        (offset is None or abs(offset) <= OFFSET_OK_MS)
        and (residual is None or residual <= RESIDUAL_OK_DB)
        and row.get("mismatch_s", 0) <= MISMATCH_OK_S
    )


# --- the report --------------------------------------------------------------------------------


def _versions() -> dict[str, Any]:
    import av  # noqa: PLC0415

    from cutpoint.ffmpeg_build import version_of  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import find_tool  # noqa: PLC0415

    return {
        "ffmpeg": version_of(find_tool("ffmpeg")),
        "pyav": av.__version__,
        "pyav_ffmpeg": getattr(av, "ffmpeg_version_info", None),
        "libav": {k: ".".join(map(str, v)) for k, v in av.library_versions.items()},
    }


def check(src: Path, *, remake: bool = False) -> dict[str, Any]:
    """The report on ``src`` (see the module's text)."""
    from cutpoint import cache, sound  # noqa: PLC0415
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.errors import FFmpegError  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import probe  # noqa: PLC0415

    src = src.resolve()
    try:
        info = probe(remap_source(src))
    except FFmpegError as err:  # a damaged file ffprobe cannot read (a lost moov atom)
        return {"file": str(src), "verdict": "unreadable", "error": str(err).strip()[-500:]}
    if remake:
        shutil.rmtree(cache.source_dir(src) / sound.FOLDER, ignore_errors=True)
    tmp = Path(tempfile.mkdtemp(prefix="soundcheck-"))
    try:
        made = run_step("sound", src, tmp / "sound.npy")
        files = sound.load(src)
        report: dict[str, Any] = {
            "file": str(src),
            "container": info.container,
            "versions": _versions(),
            "probe": {
                "duration": info.duration,
                "fstart": info.fstart,
                "tracks": info.audio_streams,
            },
            "sound": {k: made.get(k) for k in ("error", "wall_s", "peak_mb", "self_mb")},
            "rows": [],
        }
        if files is None:
            report["verdict"] = "no sound files"
            return report
        shift = files.origin - info.fstart  # ffmpeg's clock minus the files' clock
        report["sound"] |= {
            "origin": files.origin,
            "plays_s": files.plays_s,
            "tracks": [t.to_json() for t in files.tracks],
        }
        report["origin_vs_fstart_ms"] = round(shift * 1000, 2)
        report["plays_vs_probed_s"] = round(files.plays_s - info.duration, 3)
        report["rows"] = _rows(src, files, shift, info.duration, tmp)
        report["verdict"] = "agree" if all(_ok(r) for r in report["rows"]) else "differs"
        return report
    finally:
        _LAUNCHED.close()
        shutil.rmtree(tmp, ignore_errors=True)


def _rows(src: Path, files: Any, shift: float, duration: float, tmp: Path) -> list[dict]:
    from cutpoint import sound  # noqa: PLC0415

    def ours(numbers: list[int]) -> Callable[[float, float], np.ndarray]:
        def read(t0: float, t1: float) -> np.ndarray:
            parts = [sound.read(src, n, t0 - shift, t1 - shift, rate=SR, mono=True)
                     for n in numbers]  # fmt: skip
            return np.sum(parts, axis=0) if parts else np.zeros(round((t1 - t0) * SR), np.float32)

        return read

    numbers = [t.number for t in files.tracks]
    rows: list[dict] = []

    def add(step: str, record: dict, track: Any, t0: float, length: float, **cmp: Any) -> None:
        row = {"step": step, "track": track, "t0": round(t0, 3), "length_s": round(length, 3)}
        row |= {k: record.get(k) for k in ("error", "wall_s", "peak_mb")}
        if not record.get("error") and cmp:
            row |= compare(cmp["ours"], cmp["theirs"], t0, t0 + length)
        rows.append(row)

    rec = run_step("extract_tracks", src, tmp / "tracks.npy")
    for n in numbers:
        wav = Path(rec.get("wavs", {}).get(str(n), tmp / "missing.wav"))
        cmp = {"ours": ours([n]), "theirs": _wav_reader(wav)} if wav.is_file() else {}
        add("extract_tracks", rec, n, 0.0, duration, **cmp)
    rec = run_step("extract_audio", src, tmp / "mix.npy")
    wav = Path(rec.get("wavs", {}).get("mix", tmp / "missing.wav"))
    cmp = {"ours": ours(numbers), "theirs": _wav_reader(wav)} if wav.is_file() else {}
    add("extract_audio", rec, "mix", 0.0, duration, **cmp)
    rec = run_step("analysis", src, tmp / "analysis.npy")
    wav = Path(rec.get("wavs", {}).get("mix", tmp / "missing.wav"))
    cmp = {"ours": ours(numbers), "theirs": _wav_reader(wav)} if wav.is_file() else {}
    add("analysis", rec, "mix", 0.0, duration, **cmp)

    ends = sorted({t.end + shift for t in files.tracks if t.file is not None})
    points = {0.5, *(e + 0.5 for e in ends), duration / 4, duration / 2, 3 * duration / 4}
    points = sorted(p for p in map(_seek, points) if p < duration)
    for i, t0 in enumerate(points):
        out = tmp / f"w{i}.npy"
        for n in numbers:
            rec = run_step("decode_pcm", src, out, t0=t0, track=n)
            cmp = _window_cmp(out, 0, t0, ours([n])) if not rec.get("error") else {}
            add("decode_pcm", rec, n, t0, WINDOW_S, **cmp)
        rec = run_step("read_pcm_window", src, out, t0=t0)
        cmp = _window_cmp(out, 0, t0, ours(numbers)) if not rec.get("error") else {}
        add("read_pcm_window", rec, "mix", t0, WINDOW_S, **cmp)
    earliest = min(ends, default=duration / 2)
    for t0 in sorted(map(_seek, {0.5, earliest + 0.5, duration / 2})):
        if t0 >= duration:
            continue
        out = tmp / "dt.npy"
        rec = run_step("decode_tracks", src, out, t0=t0)
        for n in numbers:
            cmp = _window_cmp(out, n, t0, ours([n])) if not rec.get("error") else {}
            add("decode_tracks", rec, n, t0, WINDOW_S, **cmp)
    return rows


def _seek(t: float) -> float:
    """A seek point at ``t``, on a 10 ms grid. The readers seek to a whole ms (``-ss`` with three
    decimals), so their window starts there, not at ``t``; and a whole 10 ms is a whole sample
    at 44.1, 48, 32 and 16 kHz, where the files and ffmpeg start on the same sample (half-way
    between two, ffmpeg takes the later and :func:`cutpoint.sound.read` the even one)."""
    return round(t, 2)


def _window_cmp(out: Path, row: int, t0: float, ours: Callable) -> dict[str, Any]:
    data = np.load(out)
    return {"ours": ours, "theirs": _array_reader(data[row], t0)}


_COLUMNS = ("step", "track", "t0", "offset_ms", "start_ms", "end_ms", "residual_db", "level_db",
            "gain_ok", "mismatch_s", "wall_s", "peak_mb", "error")  # fmt: skip


def text(report: dict[str, Any]) -> str:
    """The report as a text table."""
    if report["verdict"] == "unreadable":
        return f"{report['file']}: ffprobe cannot read it\n{report['error']}\nverdict: unreadable"
    v = report["versions"]
    lines = [
        f"{report['file']} ({report['container']})",
        f"ffmpeg {v['ffmpeg']}; PyAV {v['pyav']} (ffmpeg {v['pyav_ffmpeg']}, "
        + ", ".join(f"{k} {x}" for k, x in v["libav"].items())
        + ")",
        f"sound files: made in {report['sound'].get('wall_s')} s, peak "
        f"{report['sound'].get('peak_mb')} MB, error {report['sound'].get('error')}",
    ]
    if "origin_vs_fstart_ms" in report:
        lines.append(
            f"map origin vs probe fstart: {report['origin_vs_fstart_ms']} ms; plays "
            f"{report['sound']['plays_s']:.3f} s vs probed {report['probe']['duration']:.3f} s"
        )
        for t in report["sound"]["tracks"]:
            lines.append(
                f"  track {t['track']}: {t['flag'] or t['file']} {t['rate']} Hz {t['layout']}, "
                f"start {t['start_sample'] / max(t['rate'], 1):.3f} s, gaps {t['gap_count']}, "
                f"errors {t['error_count']}"
            )
    rows = [[_cell(r.get(c)) for c in _COLUMNS] for r in report["rows"]]
    widths = [max([len(c), *(len(r[i]) for r in rows)]) for i, c in enumerate(_COLUMNS)]
    lines.append("  ".join(c.ljust(w) for c, w in zip(_COLUMNS, widths, strict=True)))
    lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    lines.append(f"verdict: {report['verdict']}")
    return "\n".join(lines)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)[:60]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_step"]:
        return _child(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="the recording")
    parser.add_argument("--remake", action="store_true", help="make the sound files again")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    report = check(args.source, remake=args.remake)
    print(json.dumps(report, indent=2) if args.json else text(report))
    return 0 if report["verdict"] == "agree" else 1


if __name__ == "__main__":
    sys.exit(main())
