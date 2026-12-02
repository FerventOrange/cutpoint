"""A segment row naming a 360 recording's ``.insv`` is planned, subtitled and recorded as the
row of its proxy, the file analysis transcribed (#1450). Invented footage and transcripts; no
ffmpeg (the probe is faked) and nothing is rendered."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import media_info, write
from cutpoint import cache, clips, sources, srt
from cutpoint.pano import project as pano_project
from pano_helpers import INSV, LRV, x3clip

WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]


def transcribe(path: Path) -> None:
    """Cache a transcript of invented words, one per second from 1 s, for ``path``."""
    words = [{"start": 1.0 + i, "end": 1.8 + i, "word": w} for i, w in enumerate(WORDS)]
    seg = {"start": 1.0, "end": 9.0, "text": " ".join(WORDS), "words": words}
    cache.save_json(cache.source_dir(path) / "transcript-small.json", [seg])


def project(home: Path, tmp_path: Path, *folders: str, scan: bool = True) -> tuple[Path, list[Any]]:
    """Project ``p`` with one X3 recording per ``folders`` entry, each transcribed (proxy only);
    ``(project, clips)``."""
    found = []
    for i, folder in enumerate(folders or ("cam",), 1):
        names = [LRV, *INSV]
        for n in names:
            write(tmp_path / folder / n, b"")
        found.append(
            x3clip(
                clip_id=f"00{i}",
                lrv=str(tmp_path / folder / LRV),
                insv=[str(tmp_path / folder / n) for n in INSV],
                duration=60,
            )
        )
        transcribe(tmp_path / folder / LRV)
    p = home / "projects" / "p"
    p.mkdir(parents=True)
    if scan:
        pano_project.save(p, found)
    write(p / "highlights.json", json.dumps({"style": "action-cam", "candidates": []}))
    return p, found


def plan(p: Path, source: str, monkeypatch: pytest.MonkeyPatch) -> clips.ClipPlan:
    monkeypatch.setattr(clips, "probe", lambda path: media_info(Path(path), 60.0))
    monkeypatch.setattr(
        sources, "audio_window", lambda _s, _i, t0, _t1: (np.zeros(0, np.float32), t0)
    )
    row = {"source": source, "start": 3.2, "end": 5.4, "label": "a"}
    options = clips.ExportOptions()
    setup = clips._setup(p, clips.Selection(segments=[row]), options)
    (one,) = clips._plan_export(p, setup, options, p / "clips").plans
    return one


def subtitles(tmp_path: Path, one: clips.ClipPlan) -> str:
    out = tmp_path / "out" / one.name
    write(out, b"")
    name = srt.ClipSubtitles().write(out, one.entry["source"], one.start, one.end)
    return "" if name is None else (out.parent / name).read_text(encoding="utf-8")


def test_an_insv_row_gets_the_edges_and_subtitles_of_the_proxy_row(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, (clip,) = project(home, tmp_path)
    proxy = plan(p, clip.source, monkeypatch)
    insv = plan(p, clip.insv[0], monkeypatch)
    assert (insv.start, insv.end, insv.speech) == (proxy.start, proxy.end, proxy.speech)
    assert (insv.start, insv.end) != (3.2, 5.4)  # the speech-aware pass moved the edges
    assert subtitles(tmp_path, insv) == subtitles(tmp_path, proxy) != ""
    assert insv.src == proxy.src and insv.entry["source"] == clip.source


def test_a_plain_project_keeps_its_rows_as_they_are(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, (clip,) = project(home, tmp_path, scan=False)  # no pano.json: not a 360 project
    row = plan(p, clip.insv[0], monkeypatch)
    assert row.entry["source"] == clip.insv[0] and row.src == Path(clip.insv[0])
    assert row.speech is not None and (row.start, row.end) == (3.2, 5.4)  # nothing transcribed
    assert subtitles(tmp_path, row) == ""


def test_a_name_two_cameras_share_matches_no_clip_and_the_row_stays_as_given(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, _ = project(home, tmp_path, "camA", "camB")
    moved = str(tmp_path / "elsewhere" / INSV[0])  # another folder: only the name can match
    write(Path(moved), b"")
    row = plan(p, moved, monkeypatch)
    assert row.entry["source"] == moved and row.src == Path(moved) and not row.pano
    assert (row.start, row.end) == (3.2, 5.4)
