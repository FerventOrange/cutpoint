"""``PanoExporter.export`` (the 360 clip hand-off) and ``frame_people`` (per-frame people
features). Synthetic clips and detections only; the ffmpeg render itself is replaced."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import media_info, set_config, write
from cutpoint import clipresume, clips, extend, folders, planning
from cutpoint.pano import candidates as C
from cutpoint.pano import director as D
from cutpoint.pano import geometry as G
from cutpoint.pano import project as P
from cutpoint.pano import render as R
from cutpoint.pano import views as VW
from cutpoint.pano.x3 import X3Clip
from pano_helpers import INSV, LRV, x3clip


# --------------------------------------------------------------------------- export
@pytest.fixture
def exporter(tmp_path: Path, monkeypatch):
    """An exporter over one synthetic clip with the path planning and the render replaced by
    recorders. Returns ``(exporter, clip, calls)``."""
    clip = X3Clip("001", "20240101_100000", "5.7k", str(tmp_path / "VID_001.lrv"), ["a_00_.insv"])
    calls: dict[str, Any] = {"render": [], "path_for": [], "mode": "dfisheye", "preview": True}

    def resolve(c, prefer="auto"):
        return P.RenderSource(
            calls["mode"], ("f",), "dfisheye", False, calls["preview"], calls["mode"]
        )

    def render_segment(c, path, start, end, out, **kw):
        calls["render"].append(
            {"clip": c, "path": path, "start": start, "end": end, "out": out, **kw}
        )
        return {"seconds": 2.0, "realtime": 1.5, "read_error": calls.get("read_error"),
                "sound": calls.get("sound"), "extra": 7}  # fmt: skip

    monkeypatch.setattr(R, "load", lambda p: {P.norm(clip.source): clip})
    monkeypatch.setattr(R, "resolve_source", resolve)
    monkeypatch.setattr(R, "render_segment", render_segment)
    ex = R.PanoExporter(tmp_path, tmp_path / "clips")
    path = {"keys": [], "planned": {"start": 1.0, "end": 5.0}}

    def path_for(c, name, start, end, kind, reuse=None, selected=None):
        calls["path_for"].append((c.clip_id, name, start, end, kind, reuse, selected))
        return path, tmp_path / "pano_paths" / "clips" / "001_a.json"

    monkeypatch.setattr(ex, "path_for", path_for)
    calls["path"] = path
    return ex, clip, calls


def test_export_hands_the_renderer_the_peak_filter(tmp_path: Path, exporter) -> None:
    ex, clip, calls = exporter
    ex.export(clip.source, 1.0, 5.0, tmp_path / "clips" / "001_a.mp4", audio_fade=0.3,
              peaks=",acompressor=x")  # fmt: skip
    assert calls["render"][0]["peaks"] == ",acompressor=x"


def test_export_plans_a_path_renders_it_and_returns_the_manifest_record(
    tmp_path: Path, exporter
) -> None:
    ex, clip, calls = exporter
    out = tmp_path / "clips" / "001_a.mp4"
    err, rec, said = ex.export(
        clip.source, 1.0, 5.0, out, audio_fade=0.3, kind="laughter", selected=(1.5, 4.5)
    )
    assert err is None and said is None
    assert calls["path_for"] == [("001", "001_a.mp4", 1.0, 5.0, "laughter", None, (1.5, 4.5))]
    (r,) = calls["render"]
    assert (r["clip"], r["path"], r["start"], r["end"], r["out"]) == (
        clip,
        calls["path"],
        1.0,
        5.0,
        out,
    )
    assert r["audio_fade"] == 0.3
    assert r["fmt"] == R.Format360() and r["work_dir"] == ex.paths_dir
    assert r["src"].mode == "dfisheye" and r["grade"] is None
    # the render's record plus the clip id, the path file and the format; read_error moves out
    assert rec == {
        "seconds": 2.0,
        "realtime": 1.5,
        "extra": 7,
        "clip": "001",
        "path_file": str(tmp_path / "pano_paths" / "clips" / "001_a.json"),
        "format": [1920, 1080],
    }


def test_export_returns_the_read_error_and_sound_of_the_render_apart_from_the_record(
    tmp_path: Path, exporter
) -> None:
    ex, clip, calls = exporter
    calls["read_error"] = {"at": 3.2, "error": "bad packet"}
    calls["sound"] = "unreadable"
    err, rec, said = ex.export(clip.source, 1.0, 5.0, tmp_path / "001_a.mp4", audio_fade=0.0)
    assert err == {"at": 3.2, "error": "bad packet"} and said == "unreadable"
    assert "read_error" not in rec and "sound" not in rec


def test_a_vertical_exporter_renders_9_16(tmp_path: Path, exporter) -> None:
    ex, clip, calls = exporter
    ex.fmt = R.Format360(1080, 1920)
    _, rec, _ = ex.export(clip.source, 1.0, 5.0, tmp_path / "001_a.mp4", audio_fade=0.0)
    assert rec["format"] == [1080, 1920]
    assert calls["render"][0]["fmt"].height == 1920


def test_a_source_that_is_not_an_x3_clip_of_the_project_is_refused(
    tmp_path: Path, exporter
) -> None:
    ex, _clip, calls = exporter
    with pytest.raises(ValueError, match="not an X3 clip"):
        ex.export(str(tmp_path / "plain.mp4"), 0.0, 3.0, tmp_path / "x.mp4", audio_fade=0.0)
    assert calls["render"] == [] and calls["path_for"] == []


def test_the_preview_quality_warning_is_logged_once_per_exporter(
    tmp_path: Path, exporter, caplog
) -> None:
    ex, clip, calls = exporter
    with caplog.at_level(logging.WARNING, logger=R.logger.name):
        for k in range(2):
            ex.export(clip.source, 1.0, 5.0, tmp_path / f"00{k}_a.mp4", audio_fade=0.0)
    assert caplog.text.count("PREVIEW quality") == 1
    caplog.clear()
    calls["preview"] = False
    ex._warned = False
    with caplog.at_level(logging.WARNING, logger=R.logger.name):
        ex.export(clip.source, 1.0, 5.0, tmp_path / "003_a.mp4", audio_fade=0.0)
    assert caplog.text == ""  # a stitched source is no preview


# --------------------------------------------------------------------------- frame_people
def det(frame: int, label: int, score: float, height: float, ray) -> list[float]:
    """A ``DET_COLS`` row: frame, label, score, yaw, pitch, width, height, wearer deg, ray."""
    return [frame, label, score, 0.0, 0.0, height / 2, height, 0.0, *ray]


AWAY = (1.0, 0.0, 0.0)  # ~87 deg from the wearer's direction: another person
WEARER = tuple(G.WEARER_V)


def views(rows: list[list[float]], n: int = 3) -> VW.PanoViews:
    d = np.array(rows, np.float32).reshape(-1, 11)
    return VW.PanoViews(
        t=np.arange(n, dtype=np.float32),
        emb=np.zeros((n, 9, 768), np.float16),
        det=d,
        box_emb=np.zeros((0, 768), np.float16),
        box_idx=np.zeros(0, np.int64),
    )


def test_frame_people_counts_others_and_measures_the_nearest_and_sees_the_wearer() -> None:
    close_deg = VW.PeopleRules360().close_height_deg
    pv = views(
        [
            det(0, 1, 0.9, 20.0, AWAY),
            det(0, 1, 0.9, 40.0, AWAY),  # the nearest of two others
            det(1, 1, 0.9, 40.0, WEARER),  # the wearer, not another person
            det(2, 1, 0.3, 30.0, AWAY),  # too unsure
            det(2, 1, 0.9, 3.0, AWAY),  # too small
            det(2, 2, 0.9, 30.0, AWAY),  # not a person
        ]
    )
    out = VW.frame_people(pv)
    assert out["count"].tolist() == [2.0, 0.0, 0.0]
    assert out["close"] == pytest.approx([40.0 / close_deg, 0.0, 0.0])
    assert out["self"].tolist() == [0.0, 1.0, 0.0]
    assert all(v.dtype == np.float32 for v in out.values())


def test_a_person_taller_than_the_close_limit_has_close_one() -> None:
    out = VW.frame_people(views([det(0, 1, 0.9, 60.0, AWAY)], n=1))
    assert out["close"].tolist() == [1.0]


def test_the_people_rules_decide_who_counts() -> None:
    pv = views([det(0, 1, 0.3, 30.0, AWAY)], n=1)
    assert VW.frame_people(pv)["count"].tolist() == [0.0]
    assert VW.frame_people(pv, VW.PeopleRules360(min_score=0.2))["count"].tolist() == [1.0]


def test_no_detections_give_all_zero_features() -> None:
    out = VW.frame_people(views([], n=4))
    assert set(out) == {"count", "close", "self"}
    assert all(v.shape == (4,) and not v.any() for v in out.values())


# --------------------------------------------------------------------------- resume (#1938)
NAMES = ["001_a.mp4", "002_b.mp4"]


class Run:
    """A project with two moments of one 360 clip; path planning and render are faked, the rest
    is the real export. ``rendered``: the clips rendered, ``on_render`` is called with each."""

    def __init__(self, home: Path, tmp_path: Path, monkeypatch) -> None:
        self.home, self.footage = home, tmp_path / "footage"
        for name in [*INSV, LRV]:
            write(self.footage / name, "x")
        self.lrv = self.footage / LRV
        self.clip = x3clip(
            lrv=str(self.lrv), insv=[str(self.footage / n) for n in INSV], duration=60.0
        )
        self.project = home / "projects" / "p"
        self.project.mkdir(parents=True)
        P.save(self.project, [self.clip])
        self.out = self.project / "clips"
        self.options = clips.ExportOptions(smart_tail_on=False, speech_aware=False)
        self.yaw, self.start = 0.0, 1.0
        self.read_error: dict[str, Any] | None = None
        self.sound: str | None = None  # the render's manifest "sound" (ClipSound.mark)
        self.rendered: list[str] = []
        self.on_render: Any = lambda name: None
        monkeypatch.setattr(C, "plan_path", self.plan_path)
        monkeypatch.setattr(R, "render_segment", self.render)
        for module in (clips, extend):
            monkeypatch.setattr(module, "probe", lambda p: media_info(p, 60.0))
        monkeypatch.setattr(planning.sources, "readable_range", lambda _src, _t, d: (0.0, d))

    def plan_path(self, _project, _clip, start, end, *_a) -> tuple:
        key = {"t": start, "yaw": self.yaw, "pitch": 0.0, "fov": 90.0}
        span = {"start": start, "end": end}
        return {"version": D.PATH_VERSION, "keys": [key], "planned": span}, False, None

    def render(self, _clip, path, start, end, out, *, src, **_kw) -> dict[str, Any]:
        self.on_render(out.name)
        self.rendered.append(out.name)
        write(out, f"{len(self.rendered)} {path['keys'][0]['yaw']} {start}")
        return {"mode": src.mode, "inputs": list(src.inputs), "read_error": self.read_error,
                "sound": self.sound, "seconds": float(len(self.rendered)),
                "realtime": 1.0}  # fmt: skip

    def clips(self) -> list[str]:
        """Export; the clips rendered."""
        self.rendered.clear()
        segs = [
            {"source": str(self.lrv), "start": s, "end": s + 4, "label": label}
            for s, label in ((self.start, "a"), (20.0, "b"))
        ]
        sel = clips.Selection(segments=write(self.project / "seg.json", json.dumps(segs)))
        clips.export_clips(self.project, selection=sel, options=self.options, force=True)
        return self.rendered

    def extend(self) -> list[str]:
        self.rendered.clear()
        pad = extend.Padding(1.0, 1.0)
        extend.extend_clips(
            self.out, pad, out_dir=self.out, force=True,
            speech=extend.boundaries.SpeechSettings(enabled=False),
        )  # fmt: skip
        return self.rendered

    def stop_at_second(self, name: str) -> None:
        if name == NAMES[1]:
            raise KeyboardInterrupt

    def entries(self) -> list[dict[str, Any]]:
        return json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))["clips"]


@pytest.fixture
def run(home: Path, tmp_path: Path, monkeypatch) -> Run:
    return Run(home, tmp_path, monkeypatch)


def test_after_a_refused_swap_no_360_clip_is_rendered_again(run: Run) -> None:
    run.read_error = {"end": 22.0, "failure_time": 22.0, "messages": ["bad packet"]}
    mine = run.out / NAMES[0]
    run.on_render = lambda name: name == NAMES[1] and write(mine, "mine")
    with pytest.raises(FileExistsError, match="Cannot replace 001_a"):
        run.clips()
    assert mine.read_text(encoding="utf-8") == "mine"
    mine.rename(run.project / "moved.mp4")
    run.on_render = lambda name: None
    assert run.clips() == []
    first, second = run.entries()
    assert (run.out / NAMES[0]).read_text(encoding="utf-8") == "1 0.0 1.0"
    assert first["pano"]["seconds"] == 1.0 and second["pano"]["seconds"] == 2.0
    assert first["pano"]["path_file"].endswith("001_a.json")
    assert second["read_error"] == run.read_error and second["end"] == 22.0
    assert not folders.resume_path(run.out).exists()


@pytest.mark.parametrize("name", [*NAMES, "manifest.json"])
def test_extend_in_place_keeps_every_360_clip_after_a_stop(run: Run, name: str) -> None:
    run.clips()
    mine = run.out / name
    text = mine.read_text(encoding="utf-8") + "\n" * 50

    def put(rendered: str) -> None:
        if rendered == NAMES[1]:
            mine.unlink()
            write(mine, text)

    run.on_render = put
    # a manifest not as Cutpoint recorded it: none of the folder is provably its own
    said = (
        "cannot tell that they are its own" if name == "manifest.json" else f"Cannot replace {name}"
    )
    with pytest.raises(FileExistsError, match=said):
        run.extend()
    run.on_render = lambda name: None
    if name == "manifest.json":  # stopped before any render from now on, the file kept
        with pytest.raises(FileExistsError, match=said):
            run.extend()
        assert run.rendered == [] and mine.read_text(encoding="utf-8") == text
        return
    with pytest.raises(FileExistsError, match=f"Cannot replace {name}"):
        run.extend()
    assert run.rendered == [] and mine.read_text(encoding="utf-8") == text
    mine.rename(run.project / "moved.mp4")
    assert run.extend() == []
    assert [(e["file"], e["start"]) for e in run.entries()] == [(NAMES[0], 0.0), (NAMES[1], 19.0)]
    assert all((run.out / n).is_file() for n in NAMES)


def test_an_interrupted_360_export_renders_only_the_rest(run: Run) -> None:
    run.on_render = run.stop_at_second
    with pytest.raises(KeyboardInterrupt):
        run.clips()
    with pytest.raises(KeyboardInterrupt):  # taken over, then interrupted again
        run.clips()
    assert run.rendered == []
    run.on_render = lambda name: None
    assert run.clips() == [NAMES[1]]


@pytest.mark.parametrize("command", ["clips", "extend"])
@pytest.mark.parametrize("mark", ["unreadable", "unconfirmed", None])
def test_a_360_clip_has_the_sound_mark_of_its_render_also_when_taken_over(
    run: Run, command: str, mark: str | None
) -> None:
    """The manifest ``sound`` of a 360 clip is its render's, as for a flat clip (absent for
    None), on a fresh run and for a clip taken over from an interrupted one."""
    export = getattr(run, command)

    def start() -> None:  # extend in place: of a fresh clips folder
        run.sound = None
        if command == "extend":
            run.clips()
        run.sound = mark

    start()
    assert export() == NAMES
    want = [mark] * 2 if mark else []
    assert [e["sound"] for e in run.entries() if "sound" in e] == want
    start()
    run.on_render = run.stop_at_second
    with pytest.raises(KeyboardInterrupt):
        export()
    run.sound, run.on_render = None, lambda name: None
    assert export() == [NAMES[1]]  # the first taken over, with its mark; the second rendered
    assert [e.get("sound") for e in run.entries()] == [mark, None]


def test_a_360_clip_swapped_during_a_stopped_export_is_kept(run: Run) -> None:
    run.clips()
    mine = run.out / NAMES[0]
    run.start = 1.5

    def stop(name: str) -> None:
        if name == NAMES[1]:
            mine.unlink()
            write(mine, "something of mine")
        run.stop_at_second(name)

    run.on_render = stop
    with pytest.raises(KeyboardInterrupt):
        run.clips()
    run.on_render = lambda name: None
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.mp4 .*Move"):
        run.clips()
    assert run.rendered == [] and mine.read_text(encoding="utf-8") == "something of mine"
    mine.rename(run.project / "moved.mp4")
    assert run.clips() == [NAMES[1]]
    assert [e["file"] for e in run.entries()] == NAMES


def test_an_interrupted_360_export_tries_a_read_error_again(run: Run) -> None:
    run.read_error = {"end": 3.0, "failure_time": 3.0, "messages": []}
    run.on_render = run.stop_at_second
    with pytest.raises(KeyboardInterrupt):
        run.clips()
    run.on_render, run.read_error = (lambda name: None), None
    assert run.clips() == NAMES


def _touch(f: Path) -> None:
    os.utime(f, ns=(10**18, 10**18))


CHANGES = {
    "camera path": lambda r, _m: setattr(r, "yaw", 30.0),
    "range": lambda r, _m: setattr(r, "start", 1.5),
    "source": lambda r, _m: write(P.sdk_output(r.clip), "stitched"),
    "proxy": lambda r, _m: _touch(r.lrv),
    "lens file": lambda r, _m: _touch(r.footage / INSV[1]),
    "cmd_every": lambda r, _m: setattr(r, "options", replace(r.options, pano_cmd_every=3)),
    "audio fade": lambda r, _m: setattr(r, "options", replace(r.options, audio_fade=0.5)),
    "config": lambda r, _m: set_config(r.home, pano={"level_strength": 0.2}),
    "config cmd_every": lambda r, _m: set_config(r.home, pano={"cmd_every": 2}),
    "version": lambda _r, m: m.setattr(clipresume, "__version__", "0.0.0-other"),
}


@pytest.mark.parametrize("change", CHANGES)
def test_a_finished_360_clip_is_not_taken_over_when_something_changed(
    run: Run, monkeypatch, change: str
) -> None:
    run.on_render = run.stop_at_second
    with pytest.raises(KeyboardInterrupt):
        run.clips()
    CHANGES[change](run, monkeypatch)
    run.on_render = lambda name: None
    assert run.clips() == NAMES


@pytest.mark.parametrize("edited", [False, True])
def test_an_interrupted_extend_takes_a_360_clip_over_unless_its_path_was_edited(
    run: Run, edited: bool
) -> None:
    run.clips()
    path = run.project / "pano_paths" / "clips" / "001_a.json"

    def stop(name: str) -> None:
        if name == NAMES[0] and edited:  # while it renders: the clip has the old path
            doc = json.loads(path.read_text(encoding="utf-8"))
            doc["keys"][0]["yaw"] = 45.0
            path.write_text(json.dumps(doc), encoding="utf-8")
        run.stop_at_second(name)

    run.on_render = stop
    with pytest.raises(KeyboardInterrupt):
        run.extend()
    run.on_render = lambda name: None
    assert run.extend() == (NAMES if edited else [NAMES[1]])
    assert [e["start"] for e in run.entries()] == [0.0, 19.0]
