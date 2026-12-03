"""telemetry-parser 0.4.0 hands GoPro streams over as typed values (``{'u8': 1}``, ``{'f32': x}``)
where 0.3 gave raw bytes or plain numbers (#1487 F3). Each case feeds a 0.4-format group and a
0.3-format one built from the same numbers and expects the same result. Synthetic values only."""

from __future__ import annotations

import struct

import pytest

import test_telemetry as tt
from cutpoint import telemetry


def _typed(fmt: str, values) -> list[dict]:
    return [{fmt: v} for v in values]


# ------------------------------------------------------------------------- wind
PAIRS = [[3, 80]] * 10  # (state, meter): the meter is the second value


def _wind_grid(monkeypatch, data) -> list[float]:
    groups = [g for g in tt._ride_groups(gps=False) if "WindProcessing" not in g]
    groups.append({"WindProcessing": {"TimestampUs": 50_000_000, "Data": data}})
    monkeypatch.setattr(tt, "_ride_groups", lambda gps=True: groups)
    return tt._compute_ride(monkeypatch, gps=False).grid["wind"][tt._bins(50, 51)].tolist()


@pytest.mark.parametrize("fmt", [None, "u8"], ids=["plain-hero9-10", "typed-hero8"])
def test_wind_meter_is_the_second_value_of_each_pair_in_both_formats(monkeypatch, fmt):
    data = PAIRS if fmt is None else [_typed(fmt, p) for p in PAIRS]
    want = [0.8] * 10
    assert _wind_grid(monkeypatch, data) == pytest.approx(want)


# ------------------------------------------------------------------------- faces
# ver, conf, id, x, y, w, h, <2 more u8>: struct ">BBHHHHHBB"
FACES = [(1, 90, 1, 0, 0, 6553, 6553, 0, 0), (1, 90, 2, 10, 20, 32767, 32767, 0, 0)]
FACE_FMT = ["u8", "u8", "u16", "u16", "u16", "u16", "u16", "u8", "u8"]


def _typed_face(rec) -> list[dict]:
    return [{f: v} for f, v in zip(FACE_FMT, rec, strict=True)]


def _face_groups(raw_form: bool, records):
    if raw_form:
        raw = tt._klv("FACE", 14, [struct.pack(">BBHHHHHBB", *r) for r in records])
    else:
        raw = [e for r in records for e in _typed_face(r)]
    return [{"FACE": {"TimestampUs": 1_000_000, "0x46414345": raw}}]


def test_typed_face_records_give_the_same_largest_area_as_raw_bytes():
    want = telemetry._faces(_face_groups(True, FACES))
    got = telemetry._faces(_face_groups(False, FACES))
    assert want[1].tolist() == pytest.approx([0.25], abs=0.001)
    assert [a.tolist() for a in got] == [a.tolist() for a in want]


# ------------------------------------------------------------------------- scene
def _as_float(label: bytes) -> float:
    return struct.unpack(">f", label)[0]


def _scen_groups(raw_form: bool, labels):
    if raw_form:
        raw = tt._klv("SCEN", 8, [lab + struct.pack(">f", p) for lab, p in labels])
    else:
        raw = [[{"f32": v}] for lab, p in labels for v in (_as_float(lab), p)]
    return [{"SCEN": {"TimestampUs": 2_000_000, "0x5343454e": raw}}]


LABELS = [(b"SNOW", 0.125), (b"INDO", 0.75), (b"URBA", 0.25)]


def test_typed_scene_labels_give_the_same_indoor_probability_as_raw_bytes():
    want = telemetry._scen_indoor(_scen_groups(True, LABELS))
    got = telemetry._scen_indoor(_scen_groups(False, LABELS))
    assert want[1].tolist() == pytest.approx([0.75])
    assert [a.tolist() for a in got] == [a.tolist() for a in want]


def test_typed_scene_without_an_indoor_label_reads_zero():
    labels = [(b"SNOW", 0.5), (b"URBA", 0.25)]
    for raw_form in (True, False):
        t, indoor = telemetry._scen_indoor(_scen_groups(raw_form, labels))
        assert t.tolist() == [2.0] and indoor.tolist() == [0.0]
