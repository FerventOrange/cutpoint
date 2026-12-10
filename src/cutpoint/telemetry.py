"""GoPro GPMF telemetry (HERO 9-13): speed, airtime, crashes, lifts, on a 0.1 s grid.

Insta360 X3 clips (``.lrv`` / ``.insv`` sources) are read from the IMU trailer of
their ``_00_.insv`` (see :mod:`cutpoint.pano.x3`): accel and gyro only, no
GPS, so speed is NaN, stops come from low vibration and the start time comes
from the file name.

``telemetry-parser`` (gyroflow) reads the "GoPro MET" track of an MP4. It reads
the whole file, so it is fast from a local disk or the OS cache and slow from
slow or network storage: run ``cutpoint stage`` first (the parser is pointed at the
staged copy).

Per source, :func:`extract` returns a :class:`Telemetry` with these 0.1 s grids:

    speed_kmh   GPS9 3D speed, fix >= 3 and DOP < 5 only, 1 s median, short gaps
                interpolated; NaN where there is no usable fix
    alt_m       GPS altitude (MSL), smoothed; NaN without a fix
    accel_g     peak |accel| per bin (g); the sensor saturates near 8 g
    yaw_dps     gyro rate around the gravity axis (deg/s); gravity = 1 s low-pass
                of the accelerometer, so it is in the same frame as the gyro
    vibration   std of |accel| over 1 s (g): ~0 standing/riding a lift, high riding
    carve       0-1: turn rhythm (std of yaw rate over 2 s) x speed factor
    airtime     0-1 plateau over each airtime event (take-off .. landing)
    crash       0-1 plateau over each crash event (impact followed by a stop)
    lift_mask   1 on a lift (GPS climb >= 0.5 m/s at < 30 km/h, held >= 30 s)
    still_mask  1 when stopped (GPS < 3 km/h, or no GPS and vibration < 0.04 g)
    wind        GoPro WindProcessing meter / 100
    faces       GoPro FACE detections: largest face box area (fraction of frame)
    indoor      SCEN "INDO" probability (indoors, gondola cabin)
    gps_ok      1 where speed_kmh is valid

Events (``Telemetry.events``) are ``{"type": "airtime"|"crash", "t", "end", ...}``
in source seconds: airtime has ``air_s``, ``height_m`` (g*T^2/8), ``landing_g``
and ``confidence`` (high >= 0.5 s, medium >= 0.3 s, low); crash has
``peak_g``, ``tilt_deg`` (gravity direction change: head pitch/roll), speeds
before/after and ``score``; an impact only counts when a stop follows.

:func:`join_runs` orders clips by their absolute start (GPS UTC, else the
camera's CDAT clock corrected by its TZON offset; an Insta360 X3's file-name time, in the
zone of a GoPro GPS clip of the project) and splits the day into runs
at lift rides and long gaps.
"""

from __future__ import annotations

import contextlib
import logging
import struct
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache, state
from cutpoint.config import remap_source, source_path
from cutpoint.dsp import bin_of, clean_mask, conv_same, mask_runs
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import ffprobe_json

logger = logging.getLogger(__name__)

DT = 0.1
G = 9.80665
TELEMETRY_VERSION = 3
# A crash event always ends in a stop (:func:`_crash_events` skips the others): the stop's
# share of its score.
STOP_SHARE = 0.4
_GPS_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class TelemetryParams:
    """Detection thresholds (all part of the cache key)."""

    min_fix: int = 3
    max_dop: float = 5.0
    max_speed_kmh: float = 140.0
    freefall_g: float = 0.45  # smoothed |a| below this is free fall
    min_air_s: float = 0.2
    landing_g: float = 2.5  # spike within 0.5 s after the free fall
    min_takeoff_kmh: float = 8.0  # with GPS: slower "free falls" are camera handling
    impact_g: float = 4.0
    crash_min_kmh: float = 12.0  # speed before an impact for it to count as a crash
    crash_score: float = 0.5
    lift_climb_mps: float = 0.5
    lift_max_kmh: float = 30.0
    lift_min_s: float = 30.0
    still_kmh: float = 3.0
    still_min_s: float = 4.0
    still_vibration_g: float = 0.04

    def key(self) -> str:
        """Short hash of the parameters + code version."""
        return cache.params_hash({**asdict(self), "v": TELEMETRY_VERSION})


@dataclass
class Telemetry:
    """Telemetry of one source on the analysis grid."""

    source: str
    duration: float
    grid: dict[str, np.ndarray]
    events: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        """Grid length."""
        return len(self.grid["speed_kmh"])

    def summary(self) -> dict[str, Any]:
        """Per-source numbers for logs and telemetry.json."""
        g = self.grid
        sp = g["speed_kmh"][g["gps_ok"] > 0]
        air = [e for e in self.events if e["type"] == "airtime"]
        return {
            "duration_s": round(self.duration, 1),
            "start_utc": self.meta.get("start_utc"),
            "start_local": self.meta.get("start_local"),
            "clock": self.meta.get("clock"),
            "top_speed_kmh": round(float(sp.max()), 1) if sp.size else None,
            "lift_s": round(float(g["lift_mask"].sum() * DT), 1),
            "still_s": round(float(g["still_mask"].sum() * DT), 1),
            "airtime_events": len(air),
            "airtime_high": sum(1 for e in air if e["confidence"] == "high"),
            "crash_events": sum(1 for e in self.events if e["type"] == "crash"),
            "imu_hz": self.meta.get("imu_hz"),
        }


# --------------------------------------------------------------------------- GPMF parsing
def _klv_blocks(raw: bytes) -> list[tuple[str, int, int, bytes]]:
    """Split a raw GPMF payload into ``(fourcc, size, repeat, body)`` blocks."""
    out, pos = [], 0
    while pos + 8 <= len(raw):
        fourcc = raw[pos : pos + 4].decode("latin1")
        size, repeat = raw[pos + 5], struct.unpack(">H", raw[pos + 6 : pos + 8])[0]
        n = size * repeat
        out.append((fourcc, size, repeat, raw[pos + 8 : pos + 8 + n]))
        pos += 8 + ((n + 3) & ~3)
    return out


def _flat(raw: list[Any] | tuple[Any, ...]) -> list[Any]:
    """``raw`` with its list items flattened one level."""
    out: list[Any] = []
    for item in raw:
        if isinstance(item, list | tuple):
            out.extend(item)
        else:
            out.append(item)
    return out


def _num(x: Any) -> Any:
    """A typed item of telemetry-parser 0.4 (``{'u8': 1}``) as its value; anything else as is."""
    return next(iter(x.values()), 0) if isinstance(x, dict) else x


def _typed_values(raw: Any) -> list[Any] | None:
    """The values of a stream telemetry-parser 0.4 decoded into typed items, flattened; None
    when ``raw`` holds no typed item (raw bytes or a list of ints)."""
    if not isinstance(raw, list | tuple):
        return None
    out: list[Any] = []
    typed = False
    stack = list(reversed(raw))
    while stack:
        item = stack.pop()
        if isinstance(item, list | tuple):
            stack.extend(reversed(item))
        else:
            typed = typed or isinstance(item, dict)
            out.append(_num(item))
    return out if typed else None


def _raw_bytes(raw: Any, key: str) -> bytes | None:
    """A raw GPMF payload of telemetry-parser as bytes; None when it is missing or unusable
    (logged at DEBUG).

    The parser hands it over as bytes or a list of ints; a list of lists of ints is
    flattened one level.
    """
    if raw is None:
        return None
    if isinstance(raw, bytes | bytearray | memoryview):
        return bytes(raw)
    if isinstance(raw, list | tuple):
        flat = _flat(raw)
        if all(isinstance(b, int) and not isinstance(b, bool) and 0 <= b < 256 for b in flat):
            return bytes(flat)
    logger.debug("%s: unusable raw payload (%s); skipped", key, type(raw).__name__)
    return None


def _gps_scale(raw: Any) -> list[float] | None:
    """The ``Scale`` of a GPS9 payload (missing: all 1; one value, bare or listed: for every
    field); None (logged at DEBUG) when it is unusable: not a number or a flat or once-nested
    list of 1 or at least 9 non-zero numbers."""
    if not raw:
        return [1.0] * 9
    if isinstance(raw, int | float) and not isinstance(raw, bool):  # a bare number: for every field
        return [float(raw)] * 9
    if isinstance(raw, list | tuple):
        flat = _flat(raw)
        if (len(flat) == 1 or len(flat) >= 9) and all(
            isinstance(x, int | float) and not isinstance(x, bool) and x != 0 for x in flat
        ):
            return flat * 9 if len(flat) == 1 else flat
    logger.debug("GPS9: unusable Scale (%r); skipped", raw)
    return None


def _klv_records(raw: bytes, fourcc: str, size: int, key: str) -> list[list[bytes]] | None:
    """The records of every ``fourcc`` block of ``size`` bytes each in ``raw``, one list per
    block; None (logged at DEBUG) when a block is shorter than its declared repeat."""
    out = []
    for got, sz, repeat, body in _klv_blocks(raw):
        if got != fourcc or sz != size:
            continue
        if len(body) < size * repeat:
            logger.debug(
                "%s: truncated payload (%d of %d bytes); skipped", key, len(body), size * repeat
            )
            return None
        out.append([body[i * size : (i + 1) * size] for i in range(repeat)])
    return out


def _payload_times(groups: list[dict[str, Any]], key: str) -> list[tuple[float, Any]]:
    """``(start_s, stream dict)`` for every payload carrying ``key``."""
    out = []
    for g in groups:
        v = g.get(key)
        if isinstance(v, dict) and "TimestampUs" in v:
            out.append((int(v["TimestampUs"]) / 1e6, v))
    return out


def _spread(times: list[float], counts: list[int], default_dt: float) -> list[np.ndarray]:
    """Sample times inside each payload: evenly between consecutive payload starts."""
    res = []
    for i, (t, n) in enumerate(zip(times, counts, strict=True)):
        span = (times[i + 1] - t) if i + 1 < len(times) else n * default_dt
        res.append(t + np.arange(n) * (span / max(n, 1)))
    return res


def _gps9(groups: list[dict[str, Any]]) -> np.ndarray:
    """GPS9 rows ``[t, lat, lon, alt, v2d, v3d, days, secs, dop, fix]`` (10 Hz)."""
    pays = _payload_times(groups, "GPS9")
    rows: list[list[float]] = []
    blocks = []
    for t, v in pays:
        raw = _raw_bytes(v.get("0x47505339"), "GPS9")
        scale = None if raw is None else _gps_scale(v.get("Scale"))
        if raw is None or scale is None:
            blocks.append((t, []))
            continue
        recs = []
        for block in _klv_records(raw, "GPS9", 32, "GPS9") or []:
            for rec in block:
                r = struct.unpack(">lllllllHH", rec)
                # Scale comes from the file: keep the old truncating zip on odd lengths.
                recs.append([a / b for a, b in zip(r, scale, strict=False)])
        blocks.append((t, recs))
    times = _spread([b[0] for b in blocks], [len(b[1]) for b in blocks], 0.1)
    for ts, (_, recs) in zip(times, blocks, strict=True):
        rows += [[float(t), *r] for t, r in zip(ts, recs, strict=True)]
    return np.asarray(rows, dtype=float).reshape(-1, 10)


def _series(
    groups: list[dict[str, Any]], key: str, default_dt: float
) -> tuple[np.ndarray, list[Any]]:
    """Times and ``Data`` items of a stream that telemetry-parser decodes itself."""
    pays = [(t, v.get("Data") or []) for t, v in _payload_times(groups, key)]
    times = _spread([p[0] for p in pays], [len(p[1]) for p in pays], default_dt)
    t_all = np.concatenate(times) if times else np.zeros(0)
    data = [
        [_num(x) for x in d] if isinstance(d, list | tuple) else _num(d)
        for _, items in pays
        for d in items
    ]
    return t_all, data


def _scen_indoor(groups: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """SCEN classifier: times and the INDO (indoor) probability."""
    ts, vals = [], []
    for t, v in _payload_times(groups, "SCEN"):
        raw = v.get("0x5343454e")
        typed = _typed_values(raw)
        if typed is not None:  # (fourcc as f32, probability) pairs
            probs = {
                struct.pack(">f", a).decode("latin1"): b
                for a, b in zip(typed[0::2], typed[1::2], strict=False)
            }
            ts.append(t)
            vals.append(probs.get("INDO", 0.0))
            continue
        raw = _raw_bytes(raw, "SCEN")
        if raw is None:
            continue
        for block in _klv_records(raw, "SCEN", 8, "SCEN") or []:
            probs = {rec[:4].decode("latin1"): struct.unpack(">f", rec[4:])[0] for rec in block}
            ts.append(t)
            vals.append(probs.get("INDO", 0.0))
    return np.asarray(ts), np.asarray(vals)


def _faces(groups: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """FACE detections: times and the largest box area (fraction of the frame)."""
    ts, area = [], []
    for t, v in _payload_times(groups, "FACE"):
        raw = v.get("0x46414345")
        typed = _typed_values(raw)
        best = 0.0
        if typed is not None:  # 9 values per record: ver, conf, id, x, y, w, h, ...
            for i in range(0, len(typed) - 8, 9):
                best = max(best, (typed[i + 5] / 65535) * (typed[i + 6] / 65535))
        else:
            raw = _raw_bytes(raw, "FACE")
            blocks = None if raw is None else _klv_records(raw, "FACE", 14, "FACE")
            if blocks is None:
                continue
            for block in blocks:
                for rec in block:  # BBSSSSSBB: ver, conf, id, x, y, w, h, ...
                    _, _, _, _, _, w, h, _, _ = struct.unpack(">BBHHHHHBB", rec)
                    best = max(best, (w / 65535) * (h / 65535))
        ts.append(t)
        area.append(best)
    return np.asarray(ts), np.asarray(area)


def _start_clock(
    groups: list[dict[str, Any]], gps: np.ndarray
) -> tuple[datetime | None, int | None, str]:
    """Absolute start of the clip: GPS UTC, else camera CDAT minus its TZON offset."""
    default = groups[0].get("Default", {}) if groups else {}
    tz_min = None
    tz_raw = default.get("0x545a4f4e")
    if tz_raw is not None:
        with contextlib.suppress(TypeError, ValueError):
            tz_min = int(tz_raw)
    if len(gps):
        ok = (gps[:, 9] >= 2) & (gps[:, 6] > 0)
        if ok.any():
            i = int(np.argmax(ok))
            utc = _GPS_EPOCH + timedelta(days=gps[i, 6], seconds=gps[i, 7])
            return utc - timedelta(seconds=gps[i, 0]), tz_min, "gps"
    cdat_raw = default.get("0x43444154")
    if cdat_raw is None:
        return None, tz_min, "none"
    try:
        cdat = int(cdat_raw)
    except (TypeError, ValueError):
        return None, tz_min, "none"
    local = datetime.fromtimestamp(cdat, tz=UTC)  # local wall time as epoch
    return local - timedelta(minutes=tz_min or 0), tz_min, "camera"


# --------------------------------------------------------------------------- grid helpers
def _bin_index(t: np.ndarray, n: int) -> np.ndarray:
    return np.clip((t / DT).astype(int), 0, n - 1)


def _bin_mean(t: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    """Mean of ``v`` per 0.1 s bin, NaN for empty bins."""
    idx = _bin_index(t, n)
    s = np.bincount(idx, weights=v, minlength=n)[:n]
    c = np.bincount(idx, minlength=n)[:n]
    out = np.full(n, np.nan)
    np.divide(s, c, out=out, where=c > 0)
    return out


def _bin_max(t: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, -np.inf)
    np.maximum.at(out, _bin_index(t, n), v)
    out[~np.isfinite(out)] = np.nan
    return out


def _ffill_hold(x: np.ndarray, hold_bins: int) -> np.ndarray:
    """Forward-fill NaNs for at most ``hold_bins`` (sample-and-hold of slow streams)."""
    out = x.copy()
    last, age = np.nan, hold_bins + 1
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last, age = out[i], 0
        else:
            age += 1
            if age <= hold_bins:
                out[i] = last
    return out


def _interp_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill NaN gaps no longer than ``max_gap`` bins."""
    out = x.copy()
    ok = np.isfinite(out)
    if ok.sum() < 2:
        return out
    idx = np.arange(len(out))
    filled = np.interp(idx, idx[ok], out[ok])
    i = 0
    while i < len(out):
        if not ok[i]:
            j = i
            while j < len(out) and not ok[j]:
                j += 1
            if i > 0 and j < len(out) and j - i <= max_gap:
                out[i:j] = filled[i:j]
            i = j
        else:
            i += 1
    return out


def _rolling(x: np.ndarray, k: int, fn: str = "mean") -> np.ndarray:
    """Centered rolling mean/std (NaN-aware) over ``k`` bins."""
    k = max(1, k)
    ok = np.isfinite(x).astype(float)
    xv = np.where(ok > 0, x, 0.0)
    ker = np.ones(k)
    c = conv_same(ok, ker)
    s = conv_same(xv, ker)
    mean = np.divide(s, c, out=np.full(len(x), np.nan), where=c > 0)
    if fn == "mean":
        return mean
    s2 = conv_same(xv * xv, ker)
    var = np.divide(s2, c, out=np.full(len(x), np.nan), where=c > 0) - mean**2
    return np.sqrt(np.clip(var, 0, None))


def _rolling_median(x: np.ndarray, k: int) -> np.ndarray:
    if len(x) < k or k < 2:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, (pad, k - 1 - pad), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(xp, k)
    with np.errstate(all="ignore"):
        import warnings  # noqa: PLC0415

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(win, axis=1)


def paint_spans(n: int, spans: list[tuple[float, float, float]]) -> np.ndarray:
    """``n`` bins, each the largest value of the ``(start_s, end_s, value)`` spans over it.

    Both ends are inclusive (the bin holding ``end_s`` is painted); 0 elsewhere.
    """
    x = np.zeros(n)
    for a, b, v in spans:
        i, j = max(0, bin_of(a, DT)), min(n, bin_of(b, DT) + 1)
        if i < j:
            x[i:j] = np.maximum(x[i:j], v)
    return x


# --------------------------------------------------------------------------- detection
def _airtime_events(
    t: np.ndarray,
    am: np.ndarray,
    fs: float,
    speed: np.ndarray,
    gps_ok: np.ndarray,
    p: TelemetryParams,
) -> list[dict[str, Any]]:
    k = max(1, round(0.05 * fs))
    ams = conv_same(am, np.ones(k) / k)
    ff = ams < p.freefall_g
    runs = mask_runs(ff)
    merged: list[list[int]] = []
    for s, e in runs:  # bridge 60 ms flickers
        if merged and (t[s] - t[merged[-1][1] - 1]) < 0.06:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    n = len(speed)
    for s, e in merged:
        air = float(t[e - 1] - t[s])
        if air < p.min_air_s:
            continue
        j = min(len(am), e + int(0.5 * fs))
        landing = float(am[e:j].max()) if j > e else 0.0
        i = min(n - 1, bin_of(float(t[s]), DT))
        v = float(speed[i]) if gps_ok[i] > 0 and np.isfinite(speed[i]) else None
        if v is not None and v < p.min_takeoff_kmh:
            continue  # camera dropped / handled while standing
        landed = landing >= p.landing_g
        conf = "high" if air >= 0.5 else "medium" if air >= 0.3 else "low"
        if not landed and conf != "high":
            conf = "low"
        out.append(
            {
                "type": "airtime",
                "t": round(float(t[s]), 2),
                "end": round(float(t[e - 1]), 2),
                "air_s": round(air, 2),
                "height_m": round(G * air * air / 8, 2),
                "landing_g": round(landing, 2),
                "landed": landed,
                "speed_kmh": round(v, 1) if v is not None else None,
                "confidence": conf,
            }
        )
    return out


def _crash_events(
    t: np.ndarray,
    am: np.ndarray,
    grav: np.ndarray,
    speed: np.ndarray,
    vib: np.ndarray,
    p: TelemetryParams,
) -> list[dict[str, Any]]:
    """Impacts (>= ``impact_g``) that end in a stop.

    A high-g spike alone is common while riding (bumps, pole plants, hard
    landings), and the camera orientation changes whenever a helmet-mounted
    rider looks around, so neither counts on its own. A crash needs a stop
    right after the impact: GPS speed from >= ``crash_min_kmh`` to <= 5 km/h
    (or 25%), or, without GPS, stillness (vibration < ``still_vibration_g``).
    ``tilt_deg`` is the change of the gravity direction in the camera frame
    (head pitch/roll: lying in the snow) and raises the score; looking
    around is yaw and leaves gravity nearly unchanged.
    """
    peaks = np.flatnonzero(am >= p.impact_g)
    if not peaks.size:
        return []
    groups: list[list[int]] = [[int(peaks[0])]]
    for i in peaks[1:]:
        if t[i] - t[groups[-1][-1]] <= 1.0:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    n = len(speed)
    out = []
    for grp in groups:
        i_pk = max(grp, key=lambda i: am[i])
        tp = float(t[i_pk])

        def med(lo: float, hi: float, arr: np.ndarray = speed) -> float | None:
            a0, a1 = max(0, bin_of(lo, DT)), min(n, max(0, bin_of(hi, DT)))
            seg = arr[a0:a1]
            seg = seg[np.isfinite(seg)]
            return float(np.median(seg)) if seg.size else None

        v_before, v_after = med(tp - 3, tp - 0.5), med(tp + 1.5, tp + 5.0)
        if v_before is not None and v_after is not None:
            moving = v_before >= p.crash_min_kmh
            stopped = moving and v_after <= max(p.still_kmh + 2, 0.25 * v_before)
        else:  # no GPS: moving before (vibration), still after
            before = med(tp - 3, tp - 0.5, vib)
            moving = before is not None and before > 0.12
            after = med(tp + 1.5, tp + 4.0, vib)
            stopped = moving and (1 if after is None else after) < p.still_vibration_g
        if not stopped:
            continue
        pre = (t >= tp - 2.5) & (t <= tp - 0.5)
        post = (t >= tp + 1.5) & (t <= tp + 4.0)
        tilt = 0.0
        if pre.any() and post.any():
            g0, g1 = grav[pre].mean(0), grav[post].mean(0)
            cosang = float(np.dot(g0, g1) / (np.linalg.norm(g0) * np.linalg.norm(g1) + 1e-9))
            tilt = float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
        score = (
            0.3 * float(np.clip((am[i_pk] - 3.5) / 4.5, 0, 1))
            + STOP_SHARE
            + 0.3 * float(np.clip(tilt / 70, 0, 1))
        )
        if score < p.crash_score:
            continue
        out.append(
            {
                "type": "crash",
                "t": round(tp - 0.5, 2),
                "end": round(tp + 2.5, 2),
                "impact_t": round(tp, 2),
                "peak_g": round(float(am[i_pk]), 2),
                "tilt_deg": round(tilt, 0),
                "speed_before_kmh": round(v_before, 1) if v_before is not None else None,
                "speed_after_kmh": round(v_after, 1) if v_after is not None else None,
                "score": round(score, 2),
            }
        )
    return out


def _plateau(
    n: int, events: list[dict[str, Any]], value_key: str | None, pad_s: float = 0.3
) -> np.ndarray:
    spans = [
        (e["t"] - pad_s, e["end"] + pad_s, 1.0 if value_key is None else float(e[value_key]))
        for e in events
    ]
    return paint_spans(n, spans)


# --------------------------------------------------------------------------- telemetry probe
def _probe_gpmd(src: Path) -> int | None:
    """The stream index of the GPMF track (``gpmd``) of ``src``, or None without one.

    Raises:
        OSError, FFmpegError: ffprobe cannot read the file.
    """
    info = ffprobe_json(src, entries="stream=index,codec_tag_string", timeout=60)
    streams = info.get("streams") or []
    return next((s.get("index") for s in streams if s.get("codec_tag_string") == "gpmd"), None)


def gpmd_stream_index(src: Path) -> int | None:
    """The stream index of the GoPro GPMF track (``gpmd``) of ``src``, or None without one
    (or when ffprobe cannot read the file); only the stream list is read, within 60 s."""
    try:
        return _probe_gpmd(src)
    except (OSError, FFmpegError):
        return None


_HAS_TELEMETRY: dict[tuple[str, int, int], bool] = state.register_container(
    __name__, "_HAS_TELEMETRY", {}
)


def has_telemetry(src: Path) -> bool:
    """Whether ``src`` carries camera telemetry (a GoPro GPMF track or an Insta360 X3 IMU
    trailer); only the container's stream list is read, within 60 seconds.

    Remembered per source (path, size, modification time) for the process, so the
    analysis, the category check and ``edit`` probe a file once."""
    from cutpoint.insta360 import imu_source  # noqa: PLC0415

    try:
        st = remap_source(src).stat()
        key = (str(src), st.st_size, st.st_mtime_ns)
    except OSError:
        key = None
    if key is not None and key in _HAS_TELEMETRY:
        return _HAS_TELEMETRY[key]
    try:
        found = imu_source(src) is not None or _probe_gpmd(remap_source(src)) is not None
    except (OSError, FFmpegError):
        return False  # unreadable now: not remembered
    if key is not None:
        _HAS_TELEMETRY[key] = found
    return found


# --------------------------------------------------------------------------- IMU (shared)
_NO_TRACK = "no_track"  # telemetry cache: the file has no telemetry track (a read error is not)
_NO_TELEMETRY = "Unsupported file format"  # telemetry-parser: no telemetry in the file


def imu_read_path(src: Path) -> tuple[Path, Path | None, Path, bool]:
    """Where the IMU of ``src`` is read: ``(io, x3_imu, read_path, unstaged)``.

    ``io`` is the remapped source, ``x3_imu`` the Insta360 X3 ``_00_.insv`` (its
    IMU trailer is cheap to read) or None, ``read_path`` the file to parse (the
    staged copy when there is one); ``unstaged`` is True for a remote GoPro file
    read in place.
    """
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.insta360 import imu_source  # noqa: PLC0415
    from cutpoint.stage import is_remote, staged_path  # noqa: PLC0415

    io = remap_source(src)
    x3_imu = imu_source(io)
    read_path = x3_imu or Path(staged_path(str(io), repaired=False))  # tsrepair copies drop data
    return io, x3_imu, read_path, x3_imu is None and read_path == io and is_remote(io)


def parse_imu(
    path: Path, level: int = logging.INFO
) -> tuple[Any, list[Any], np.ndarray, np.ndarray, np.ndarray] | None:
    """``(parser, groups, t_s, accel m/s^2 (N, 3), gyro deg/s (N, 3))``, or None.

    None (logged at ``level``) when telemetry-parser says ``path`` has no telemetry
    (``Unsupported file format``); any other failure (a read error) is raised, so the
    caller does not take it for a file without telemetry. The arrays are empty when
    no sample has both sensors.
    """
    import telemetry_parser as tp_mod  # noqa: PLC0415

    try:
        parser = tp_mod.Parser(str(path))  # pyright: ignore[reportAttributeAccessIssue]  # stub gap
        groups = parser.telemetry()
        imu = parser.normalized_imu()
    except Exception as err:
        if str(err) != _NO_TELEMETRY:
            raise
        logger.log(level, "%s: no readable GoPro telemetry (%s)", path.name, err)
        return None
    # A sample can lack one sensor (seen on HERO13: 1 of 79k with accl None).
    imu = [s for s in imu or [] if s.get("accl") is not None and s.get("gyro") is not None]
    t = np.array([s["timestamp_ms"] for s in imu]) / 1000.0
    acc = np.array([s["accl"] for s in imu], dtype=float)
    gyr = np.array([s["gyro"] for s in imu], dtype=float)
    return parser, groups, t, acc, gyr


def gravity(acc: np.ndarray, k: int) -> np.ndarray:
    """Unit gravity direction per sample: ``k``-sample low-pass of the accelerometer."""
    k = max(1, k)
    g = np.stack([conv_same(acc[:, i], np.ones(k) / k) for i in range(acc.shape[1])], 1)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    return g


# --------------------------------------------------------------------------- main entry
def _compute(
    path: Path,
    duration: float,
    p: TelemetryParams,
    parsed: tuple[Any, list[Any], np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Telemetry | None:
    """Telemetry of ``path``, from ``parsed`` (its :func:`parse_imu`) or parsing it."""
    t0 = time.perf_counter()
    if parsed is None:
        parsed = parse_imu(path)
    if parsed is None:
        return None
    parser, groups, t, acc, gyr = parsed
    if not len(t) or not groups:
        logger.info("%s: no IMU telemetry", path.name)
        return None
    n = max(1, int(duration / DT) + 1)
    fs = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    am = np.linalg.norm(acc, axis=1) / G

    # Gravity-aligned yaw rate: project the gyro onto the 1 s low-passed accel.
    grav = gravity(acc, int(fs))
    yaw = (gyr * grav).sum(1)

    grid: dict[str, np.ndarray] = {}
    grid["accel_g"] = np.nan_to_num(_bin_max(t, am, n), nan=1.0)
    grid["yaw_dps"] = np.nan_to_num(_bin_mean(t, yaw, n))
    am_bin = _bin_mean(t, am, n)
    grid["vibration"] = np.nan_to_num(_rolling(am_bin, int(1.0 / DT), "std"))

    gps = _gps9(groups)
    speed = np.full(n, np.nan)
    alt = np.full(n, np.nan)
    if len(gps):
        ok = (
            (gps[:, 9] >= p.min_fix)
            & (gps[:, 8] < p.max_dop)
            & (gps[:, 5] * 3.6 <= p.max_speed_kmh)
        )
        g_ok = gps[ok]
        if len(g_ok):
            speed = _bin_mean(g_ok[:, 0], g_ok[:, 5] * 3.6, n)
            alt = _bin_mean(g_ok[:, 0], g_ok[:, 3], n)
            speed = _interp_gaps(_ffill_hold(speed, 1), 30)
            alt = _interp_gaps(_ffill_hold(alt, 1), 30)
            speed = _rolling_median(speed, 10)
            alt = _rolling_median(alt, 30)
    gps_ok = np.isfinite(speed).astype(float)
    grid["speed_kmh"], grid["alt_m"], grid["gps_ok"] = speed, alt, gps_ok

    # Carve: turn rhythm (yaw-rate std over 2 s) scaled by speed.
    yaw_std = np.nan_to_num(_rolling(grid["yaw_dps"], int(2.0 / DT), "std"))
    spd0 = np.nan_to_num(speed)
    speed_fac = (
        np.clip((spd0 - 10) / 20, 0, 1)
        if gps_ok.any()
        else np.clip((grid["vibration"] - 0.1) / 0.2, 0, 1)
    )
    grid["carve"] = np.clip(yaw_std / 45.0, 0, 1) * speed_fac

    # Lift: sustained GPS climb at modest speed; still: stopped.
    lift = np.zeros(n, bool)
    if np.isfinite(alt).any():
        h = int(15 / DT)
        a_pad = np.pad(alt, h, mode="edge")
        climb = (a_pad[2 * h :] - a_pad[: -2 * h]) / 30.0
        lift = (np.nan_to_num(climb) >= p.lift_climb_mps) & (spd0 <= p.lift_max_kmh)
        lift = clean_mask(lift, int(20 / DT), int(p.lift_min_s / DT))
    still_gps = (gps_ok > 0) & (spd0 < p.still_kmh)
    still_imu = (gps_ok == 0) & (grid["vibration"] < p.still_vibration_g)
    still = clean_mask(still_gps | still_imu, int(1.0 / DT), int(p.still_min_s / DT))
    still &= ~lift
    grid["lift_mask"], grid["still_mask"] = lift.astype(float), still.astype(float)

    # Slow streams (sample-and-hold up to their own period).
    wt, wd = _series(groups, "WindProcessing", 0.1)
    grid["wind"] = np.zeros(n)
    if len(wt):
        meter = np.array([d[1] if isinstance(d, list | tuple) else 0 for d in wd], float)
        grid["wind"] = np.nan_to_num(_ffill_hold(_bin_mean(wt, meter / 100, n), 2))
    ft, fa = _faces(groups)
    grid["faces"] = np.nan_to_num(_ffill_hold(_bin_max(ft, fa, n), 9)) if len(ft) else np.zeros(n)
    st, sv = _scen_indoor(groups)
    grid["indoor"] = (
        np.nan_to_num(_ffill_hold(_bin_mean(st, sv, n), 10)) if len(st) else np.zeros(n)
    )

    airtime = _airtime_events(t, am, fs, speed, gps_ok, p)
    airtime = [e for e in airtime if not lift[min(n - 1, bin_of(e["t"], DT))]]
    crashes = _crash_events(t, am, grav, speed, grid["vibration"], p)
    w_air = {"high": 1.0, "medium": 0.7, "low": 0.35}
    for e in airtime:
        e["strength"] = round(w_air[e["confidence"]] * float(np.clip(e["air_s"] / 0.8, 0.5, 1)), 2)
    grid["airtime"] = _plateau(n, airtime, "strength")
    grid["crash"] = _plateau(n, crashes, "score")

    start, tz_min, clock = _start_clock(groups, gps)
    meta = {
        "camera": f"{parser.camera} {parser.model}".strip(),
        "imu_hz": round(fs, 1),
        "gps_samples": len(gps),
        "start_utc": start.isoformat() if start else None,
        "start_local": (
            (start + timedelta(minutes=tz_min)).replace(tzinfo=None).isoformat(timespec="seconds")
            if start and tz_min is not None
            else None
        ),
        "clock": clock,
        "parse_s": round(time.perf_counter() - t0, 2),
    }
    events = sorted(airtime + crashes, key=lambda e: e["t"])
    return Telemetry(source=str(path), duration=duration, grid=grid, events=events, meta=meta)


def _x3_clock(tel: Telemetry, insv00: Path) -> None:
    """Start time of an Insta360 clip from its file name (camera clock, local time).

    The X3 trailer has no GPS and no GoPro CDAT/TZON, so the name
    (``VID_YYYYMMDD_HHMMSS_..``) is the only clock. Only the wall time is stored (it is
    cached per source); :func:`sync_filename_clocks` turns it into UTC per project.
    """
    from cutpoint.insta360 import parse_name  # noqa: PLC0415

    f = parse_name(insv00)
    if f is None or tel.meta.get("clock") not in (None, "none"):
        return
    local = datetime.strptime(f["date"] + f["time"], "%Y%m%d%H%M%S")
    tel.meta.update(
        {
            "start_local": local.isoformat(timespec="seconds"),
            "start_utc": None,
            "clock": "filename",
        }
    )


def cached_speed(src: Path, params: TelemetryParams | None = None) -> np.ndarray | None:
    """GPS speed (km/h, NaN where invalid) on the 0.1 s grid, from the cache only.

    Never parses the file (that reads all of it), so it is safe to call for
    any source; None when no telemetry has been extracted yet or there is none.
    """
    p = params or TelemetryParams()
    npz = cache.source_dir(src) / f"telemetry-{p.key()}.npz"
    z = cache.load_npz(npz)
    if z is None or "speed_kmh" not in z:
        return None
    speed = z["speed_kmh"].astype(np.float64)
    if "gps_ok" in z:
        speed = np.where(z["gps_ok"] > 0, speed, np.nan)
    return speed


def extract(src: Path, duration: float, params: TelemetryParams | None = None) -> Telemetry | None:
    """Telemetry of ``src`` (cached per source), or None if it has none.

    Reads the staged copy when ``cutpoint stage`` has one; otherwise warns, because
    the parser reads only the metadata and GPMF chunks, from the original's storage.

    Args:
        src: Source video (original path; ``source_remap`` and the stage apply).
        duration: Container duration (s); sets the grid length.
        params: Detection thresholds.
    """
    from cutpoint.crash import cache_imu_grids  # noqa: PLC0415
    from cutpoint.stage import storage_label  # noqa: PLC0415

    p = params or TelemetryParams()
    cdir = cache.source_dir(src)
    stem = f"telemetry-{p.key()}"
    npz, meta_path = cdir / f"{stem}.npz", cdir / f"{stem}.json"
    if npz.exists() and meta_path.exists():
        data = cache.load_json(meta_path)
        if data is not None:
            if data.get("none") == _NO_TRACK:
                return None
            # a bare ``{"none": true}`` (older runs: also written after a read error) is read again
            if "none" not in data and (grid := cache.load_npz(npz)) is not None:
                return Telemetry(
                    source=str(src),
                    duration=data["duration"],
                    grid=grid,
                    events=data["events"],
                    meta=data["meta"],
                )
    io, x3_imu, read_path, unstaged = imu_read_path(src)
    if unstaged:
        logger.warning(
            "%s is not staged: its telemetry is read from %s "
            "(`cutpoint stage` copies it to local disk)",
            src.name,
            storage_label(io),
        )
    t0 = time.perf_counter()
    parsed = parse_imu(read_path)
    tel = None if parsed is None else _compute(read_path, duration, p, parsed)
    if tel is not None:
        tel.meta["parse_s"] = round(time.perf_counter() - t0, 2)
    # The crash step's IMU grids come from the same parse (crash.imu_grids would parse again).
    cache_imu_grids(src, duration, parsed)
    if tel is not None and x3_imu is not None:
        _x3_clock(tel, x3_imu)
    if tel is None:
        cache.save_json(meta_path, {"none": _NO_TRACK})
        cache.save_npz(npz)
        return None
    tel.source = str(src)
    arrays: dict[str, Any] = {k: v.astype(np.float32) for k, v in tel.grid.items()}
    cache.save_npz(npz, **arrays)
    cache.save_json(meta_path, {"duration": duration, "events": tel.events, "meta": tel.meta})
    logger.info(
        "%s: telemetry %s (%.1fs): top %.0f km/h, %d airtime, %d crash, lift %.0fs",
        src.name,
        tel.meta.get("camera"),
        tel.meta["parse_s"],
        tel.summary()["top_speed_kmh"] or 0,
        tel.summary()["airtime_events"],
        tel.summary()["crash_events"],
        tel.summary()["lift_s"],
    )
    return tel


# --------------------------------------------------------------------------- runs / day
def sync_filename_clocks(tels: list[Telemetry], *, quiet: bool = False) -> None:
    """Give clips on the file-name clock (Insta360 X3, local wall time) a UTC start.

    The offset comes from the GoPro GPS clip of the project nearest in wall time (its
    ``start_local`` minus its GPS ``start_utc``, rounded to 15 minutes since ``start_local``
    is cut to whole seconds), clock ``filename_gopro``. Without one the computer's zone is
    used (clock ``filename``) and, when the project has clips on another clock, an INFO line
    says their order against those is unknown (``quiet`` leaves the line out). Sets
    ``start_utc``/``clock`` in each clip's ``meta`` (not cached).
    """
    named = [t for t in tels if t.meta.get("clock") in ("filename", "filename_gopro")]
    if not named:
        return
    refs = []
    for t in tels:
        if t.meta.get("clock") == "gps" and t.meta.get("start_local") and t.meta.get("start_utc"):
            loc = datetime.fromisoformat(t.meta["start_local"])
            d = loc - datetime.fromisoformat(t.meta["start_utc"]).replace(tzinfo=None)
            refs.append((loc, timedelta(minutes=15 * round(d.total_seconds() / 900))))
    for t in named:
        local = datetime.fromisoformat(t.meta["start_local"])
        if refs:
            off = min(refs, key=lambda r: abs((r[0] - local).total_seconds()))[1]
            t.meta["start_utc"] = (local - off).replace(tzinfo=UTC).isoformat()
            t.meta["clock"] = "filename_gopro"
        else:
            t.meta["start_utc"] = local.astimezone(UTC).isoformat()
            t.meta["clock"] = "filename"
    if not refs and any(t.meta.get("clock") in ("gps", "camera") for t in tels):
        if not quiet:
            logger.info(
                "Insta360 clips are dated by their file names in this computer's time zone "
                "and the project has no GoPro GPS clip to give their offset: their order "
                "against the other clips is unknown"
            )
        for t in named:
            t.meta["order"] = "unknown vs GPS clips"


def join_runs(
    tels: list[Telemetry], max_gap_s: float = 240.0, *, quiet: bool = False
) -> dict[str, Any]:
    """Order clips by absolute start and split the day into runs.

    A run is a stretch of riding (not lift, not long stops) across clips. It
    ends at a lift segment inside a clip or at an unfilmed gap longer than
    ``max_gap_s`` (typically a lift ride with the camera off). ``quiet`` leaves out the
    INFO line of :func:`sync_filename_clocks` (a second call on the same clips).

    Returns:
        ``{"clips": [...], "runs": [...], "day": {...}}``.
    """
    sync_filename_clocks(tels, quiet=quiet)
    clips = []
    for tel in tels:
        start = tel.meta.get("start_utc")
        st = datetime.fromisoformat(start).timestamp() if start else None
        clips.append(
            {
                "source": tel.source,
                "start_epoch": st,
                "duration": tel.duration,
                "start_local": tel.meta.get("start_local"),
                "clock": tel.meta.get("clock"),
                **({"order": tel.meta["order"]} if "order" in tel.meta else {}),
            }
        )
    order = sorted(
        range(len(tels)),
        key=lambda i: (clips[i]["start_epoch"] is None, clips[i]["start_epoch"] or 0, i),
    )
    segs: list[dict[str, Any]] = []  # riding segments in absolute time
    for i in order:
        tel, c = tels[i], clips[i]
        g = tel.grid
        moving = (g["lift_mask"] == 0) & (g["still_mask"] == 0)
        for s, e in mask_runs(clean_mask(moving, int(30 / DT), int(5 / DT))):
            base = c["start_epoch"]
            segs.append(
                {
                    "source": tel.source,
                    "t0": s * DT,
                    "t1": e * DT,
                    "a0": base + s * DT if base is not None else None,
                    "a1": base + e * DT if base is not None else None,
                    "lift_after": bool(e < tel.n and g["lift_mask"][e : e + int(60 / DT)].any()),
                }
            )
    runs: list[list[dict[str, Any]]] = []
    for s in segs:
        prev = runs[-1][-1] if runs else None
        if (
            prev is not None
            and not prev["lift_after"]
            and s["a0"] is not None
            and prev["a1"] is not None
            and s["a0"] - prev["a1"] <= max_gap_s
        ):
            runs[-1].append(s)
        else:
            runs.append([s])
    by_src = {tel.source: tel for tel in tels}
    out_runs = []
    for k, run in enumerate(runs, 1):
        sp, alt, dur = [], [], 0.0
        for s in run:
            g = by_src[s["source"]].grid
            a, b = bin_of(s["t0"], DT), bin_of(s["t1"], DT)
            v = g["speed_kmh"][a:b]
            sp.append(v[np.isfinite(v)])
            al = g["alt_m"][a:b]
            alt.append(al[np.isfinite(al)])
            dur += s["t1"] - s["t0"]
        sp_all = np.concatenate(sp) if sp else np.zeros(0)
        alt_all = np.concatenate(alt) if alt else np.zeros(0)
        out_runs.append(
            {
                "run": k,
                "segments": [
                    {"source": s["source"], "start": round(s["t0"], 1), "end": round(s["t1"], 1)}
                    for s in run
                ],
                "clips": list(dict.fromkeys(source_path(s["source"]).name for s in run)),
                "start_local": next(
                    (c["start_local"] for c in clips if c["source"] == run[0]["source"]), None
                ),
                "riding_s": round(dur, 1),
                "top_speed_kmh": round(float(sp_all.max()), 1) if sp_all.size else None,
                "vertical_m": round(float(alt_all.max() - alt_all.min()), 0)
                if alt_all.size
                else None,
            }
        )
    sums = [t.summary() for t in tels]
    tops = [s["top_speed_kmh"] for s in sums if s["top_speed_kmh"] is not None]
    day = {
        "clips": len(tels),
        "footage_s": round(sum(t.duration for t in tels), 1),
        "top_speed_kmh": max(tops) if tops else None,
        "runs": len(out_runs),
        "airtime_events": sum(s["airtime_events"] for s in sums),
        "airtime_high": sum(s["airtime_high"] for s in sums),
        "crash_events": sum(s["crash_events"] for s in sums),
        "lift_s": round(sum(s["lift_s"] for s in sums), 1),
        "still_s": round(sum(s["still_s"] for s in sums), 1),
    }
    return {"clips": [clips[i] for i in order], "runs": out_runs, "day": day}
