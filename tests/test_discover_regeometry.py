"""The one-time rediscovery of discovered presets of footage that is not 16:9, made before
discovery's px limits followed the picture (#1571).

The discovery is a stub and the vision model a fake (no OCR, no network); every name is
invented."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cutpoint import jsonout
from cutpoint.events import discover, feed_labels
from cutpoint.events.common import Source
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.picture import Picture
from cutpoint.events.regions import REF_VERSION
from ocr_helpers import box, text_frame


class _Mapper:
    model = "ollama@localhost:11434:m"

    def __init__(self, usable: bool = True, ready: str | None = None) -> None:
        self._usable, self._ready = usable, ready

    def usable(self, *, top_up: bool = False) -> bool:
        return self._usable

    def ready(self) -> str | None:
        return self._ready

    def release(self) -> None:
        pass


OLD_REGION = {"name": "feed", "x": 1500, "y": 100, "w": 380, "h": 160, "kind": "feed"}
PORTRAIT_RES = [1080, 1920]
LETTERBOX = Picture(656, 369, 608, 342)  # a 16:9 game in a 9:16 frame


def _installed(folder: Path, res: list[int], **disc: Any) -> Path:
    data = {
        "game": "zonewar",
        "source": "discovered",
        "player_tags": ["Kip"],
        "feed": {"kill_words": {"cracked": "kill"}, "row_notices": True},
        "regions": [OLD_REGION],
        "discovery": {"params": {}, "source_resolution": res, "mapping": REF_VERSION, **disc},
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "zonewar.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    mapper: Any = None,
    labelled: bool = False,
    size: tuple[int, int] | None = (1080, 1920),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``pipeline._discover`` over one source of "zonewar"; the discovery is stubbed and
    writes a preset of the current geometry (``labelled``: the model labelled it). The run's
    first source probes as ``size`` (width, height; None: unreadable), portrait by default."""
    from cutpoint.events import pipeline  # noqa: PLC0415

    ran: list[dict[str, Any]] = []

    def fake(srcs: Any, out: Path, game: str, params: Any, on_frame: Any = None, **kw: Any):
        ran.append(kw)
        disc = {"label_v": feed_labels.LABEL_VERSION, "hud_map": {}} if labelled else {}
        return {
            "game": game,
            "source": "discovered",
            "regions": [OLD_REGION | {"y": 108, "h": 150}],
            "feed": {"newest": "top"},
            "discovery": disc
            | {
                "source_resolution": PORTRAIT_RES,
                "mapping": REF_VERSION,
                "geometry": discover.GEOMETRY_VERSION,
                "proposals": [],
                "frames": ["x"],
            },
        }

    monkeypatch.setattr(discover, "discover_regions", fake)
    info = SimpleNamespace(width=size[0], height=size[1], duration=60.0) if size else None
    monkeypatch.setattr(discover, "probe", lambda _p: info)
    path = Path("/synthetic/footage/session.mp4")
    src = SimpleNamespace(path=path, io_path=path)
    kw: dict[str, Any] = {"hud_mapper": mapper, "labeler": lambda *_a: {}} if mapper else {}
    stats = pipeline._discover(
        home / "proj", [src], OcrParams(game="zonewar"), None, 1, "user", **kw
    )
    return stats, ran


def test_stale_geometry_is_a_discovered_preset_not_16x9_without_the_marker():
    def preset(res: Any, **disc: Any) -> dict[str, Any]:
        return {"source": "discovered", "discovery": {"source_resolution": res, **disc}}

    assert discover.stale_geometry(preset([1080, 1920]))
    assert discover.stale_geometry(preset([2560, 1080]))
    assert not discover.stale_geometry(preset([1080, 1920], geometry=discover.GEOMETRY_VERSION))
    assert not discover.stale_geometry(preset([1920, 1080]))
    assert not discover.stale_geometry(preset([1280, 720]))
    assert not discover.stale_geometry(preset(None))
    assert not discover.stale_geometry(preset(["x", 1]))
    assert not discover.stale_geometry(preset([1080, 1920]) | {"source": "user"})
    assert not discover.stale_geometry({"source": "discovered"})
    assert not discover.stale_geometry(None)


def test_a_preset_not_16x9_is_discovered_again_once_in_place(
    home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), PORTRAIT_RES)
    old = path.read_text(encoding="utf-8")
    with jsonout.run("analyze") as res:
        stats, ran = _run(home, monkeypatch)
    assert len(ran) == 1 and "covered" not in ran[0]  # a new discovery, not over the preset
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["regions"] == [OLD_REGION | {"y": 108, "h": 150}]
    assert data["discovery"]["geometry"] == discover.GEOMETRY_VERSION
    assert "proposals" not in data["discovery"]  # installed as discovery installs
    assert data["player_tags"] == ["Kip"]  # what the user set stays
    assert data["feed"] == {"kill_words": {"cracked": "kill"}, "newest": "top"}
    backup = path.with_name(f"zonewar.json.before-geometry{discover.GEOMETRY_VERSION}")
    assert backup.read_text(encoding="utf-8") != "" and json.loads(
        backup.read_text(encoding="utf-8")
    ) == json.loads(old)
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name, backup.name]  # 1
    assert stats["zonewar"]["rediscovered"] is True
    (warned,) = [r for r in caplog.records if r.getMessage().startswith("Replaced the HUD preset")]
    assert warned.levelname == "WARNING" and str(backup) in warned.getMessage()
    (code,) = [w for w in res.warnings if w["code"] == "preset_rediscovered"]  # --json too
    assert code["files"] == [str(path), str(backup)]
    _, ran = _run(home, monkeypatch)  # once
    assert ran == []


def test_a_project_preset_not_16x9_is_discovered_again_too(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _installed(home / "proj" / "hud_presets", [2560, 1080])
    _, ran = _run(home, monkeypatch)
    assert len(ran) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["discovery"]["geometry"] == 1


@pytest.mark.parametrize("res", [[1920, 1080], [1280, 720], None])
def test_a_16x9_preset_is_left_alone(home: Path, monkeypatch: pytest.MonkeyPatch, res: Any) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), res)
    old = path.read_bytes()
    _, ran = _run(home, monkeypatch)
    assert ran == [] and path.read_bytes() == old
    assert [p.name for p in path.parent.iterdir()] == [path.name]


@pytest.mark.parametrize(
    "mapper",
    [None, _Mapper(usable=False), _Mapper(ready="m runs on the CPU only, too slow to label")],
    ids=["no-labeler", "no-model", "cpu-only"],
)
def test_a_model_labelled_preset_stays_without_the_model(
    home: Path, monkeypatch: pytest.MonkeyPatch, mapper: Any
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(
        paths.presets_dir(), PORTRAIT_RES, label_v=feed_labels.LABEL_VERSION, hud_map={}
    )
    old = path.read_bytes()
    _, ran = _run(home, monkeypatch, mapper)
    assert ran == [] and path.read_bytes() == old


def test_a_model_labelled_preset_is_discovered_again_when_the_model_answers(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(
        paths.presets_dir(), PORTRAIT_RES, label_v=feed_labels.LABEL_VERSION, hud_map={}
    )
    _, ran = _run(home, monkeypatch, _Mapper(), labelled=True)
    assert len(ran) == 1 and "labeler" in ran[0]
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["discovery"]["geometry"] == discover.GEOMETRY_VERSION
    assert data["discovery"]["label_v"] == feed_labels.LABEL_VERSION
    _, ran = _run(home, monkeypatch, _Mapper(), labelled=True)
    assert ran == []


def test_a_rediscovery_the_model_gives_no_labels_keeps_the_preset_and_is_not_tried_again(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(
        paths.presets_dir(), PORTRAIT_RES, label_v=feed_labels.LABEL_VERSION, hud_map={}
    )
    old = path.read_bytes()
    _, ran = _run(home, monkeypatch, _Mapper(), labelled=False)
    assert len(ran) == 1 and path.read_bytes() == old
    _, ran = _run(home, monkeypatch, _Mapper(), labelled=False)
    assert ran == []  # recorded (hud_map.TRIED_FILE)


@pytest.mark.parametrize(("size", "marked"), [((1080, 1920), True), ((1920, 1080), False)])
def test_discovery_marks_presets_of_footage_not_16x9_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int], marked: bool
) -> None:
    """``discovery.geometry`` is written for footage that is not 16:9 only, so a 16:9 preset
    stays byte-identical."""
    from test_discover_popups import FRAMES  # noqa: PLC0415

    monkeypatch.setattr(discover, "_ocr_frames", lambda *_a, **_k: FRAMES)
    monkeypatch.setattr(
        discover, "probe", lambda _p: SimpleNamespace(width=size[0], height=size[1], duration=60.0)
    )
    src = Source(Path("/synthetic/rec.mp4"), 60.0, tmp_path / "cache", [])
    preset = discover.discover_regions([src], tmp_path / "disc", "zonewar")
    assert ("geometry" in preset["discovery"]) is marked
    assert not discover.stale_geometry(preset | {"source": "discovered"})


def test_a_preset_of_vertical_footage_is_left_alone_when_this_runs_footage_is_16x9(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preset has no geometry marker, but this run's first source is 16:9: it is not the
    picture the preset was made on, so nothing is discovered and nothing is written."""
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), PORTRAIT_RES)
    old = path.read_bytes()
    for size in [(1920, 1080), None]:  # 16:9, and a source that cannot be probed
        _, ran = _run(home, monkeypatch, size=size)
        assert ran == [] and path.read_bytes() == old
        assert [p.name for p in path.parent.iterdir()] == [path.name]  # no backup


def test_the_same_preset_is_discovered_again_when_the_first_source_is_not_16x9(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cutpoint import paths  # noqa: PLC0415

    path = _installed(paths.presets_dir(), PORTRAIT_RES)
    _, ran = _run(home, monkeypatch, size=(2560, 1080))
    assert len(ran) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["discovery"]["geometry"] == 1
    assert (path.parent / f"{path.name}.before-geometry{discover.GEOMETRY_VERSION}").is_file()


def test_a_preset_that_cannot_be_written_is_tried_once_and_warned_once(
    home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The write fails (stubbed: chmod is unreliable on Windows): the old preset stays in use,
    and the next run with the preset file unchanged neither discovers nor warns again."""
    from cutpoint import paths  # noqa: PLC0415
    from cutpoint.events import discover_run  # noqa: PLC0415

    path = _installed(paths.presets_dir(), PORTRAIT_RES)
    old = path.read_bytes()
    real = discover_run.cache.save_json

    def save(target: Any, data: Any, *a: Any, **k: Any) -> Any:
        if Path(target).name.startswith("zonewar.json"):
            raise OSError("read-only folder")
        return real(target, data, *a, **k)

    monkeypatch.setattr(discover_run.cache, "save_json", save)

    def warnings() -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "WARNING" and "Could not write the HUD preset" in r.getMessage()
        ]

    _, ran = _run(home, monkeypatch)
    assert len(ran) == 1 and len(warnings()) == 1
    assert path.read_bytes() == old  # the old preset is used
    caplog.clear()
    _, ran = _run(home, monkeypatch)
    assert ran == [] and warnings() == []  # recorded (hud_map.TRIED_FILE), the file unchanged
    assert path.read_bytes() == old


def _letterboxed_frame(b: int, k: int, menu: bool) -> dict[str, Any]:
    """A frame of a 16:9 game on a letterboxed picture (reference px). Gameplay: 14 labels in
    the left column. Menu: 24 labels over the picture's centre, none at the edges."""
    pic = LETTERBOX
    if menu:
        boxes = [
            box(
                f"Item {i}",
                round(pic.x + pic.w * (0.2 + 0.6 * (i % 6) / 5)),
                round(pic.y + pic.h * (0.3 + 0.4 * (i // 6) / 3)),
                w=60,
                h=14,
            )
            for i in range(24)
        ]
    else:
        boxes = [box(f"Label {i}", 20, 40 + i * 70, w=100, h=20) for i in range(14)]
    return text_frame("rec.mp4", b, k, boxes) | {"picture": pic.key()}


def test_fit_ref_is_made_from_the_frames_the_pictures_menu_grid_picks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``discovery.fit_ref`` is made from the frames the picture's menu grid picks (#1591).

    Until #1591 the fit check read records without a picture, so its ``fit_ref`` came from the
    frames the reference's centre cells picked (160 here, the menu frames among them). The
    check now maps every box onto its picture and keeps the picture in the ref, so it uses
    discovery's own menu test: 120 gameplay frames, the 40 menu frames left out."""
    from cutpoint.events import game_fit  # noqa: PLC0415

    frames = [_letterboxed_frame(b, k, menu=k == 3) for b in range(40) for k in range(4)]
    monkeypatch.setattr(discover, "_ocr_frames", lambda *_a, **_k: frames)
    monkeypatch.setattr(
        discover, "probe", lambda _p: SimpleNamespace(width=1080, height=1920, duration=60.0)
    )
    params = discover.DiscoverParams()
    by_picture = discover.gameplay_frames(frames, params)
    # the reference's centre cells (before #1591) took all 160 frames as gameplay
    assert len(by_picture) == 120 and len(frames) == 160
    want = game_fit.profile(by_picture, params.min_score).ref()
    other = game_fit.profile(frames, params.min_score).ref()
    assert want != other
    assert want["frames"] == 120 and want["picture"] == LETTERBOX.key()

    preset = discover.discover_regions([], tmp_path / "disc", "zonewar", params)
    assert preset["discovery"]["fit_ref"] == want
    assert preset["discovery"]["fit_ref"] != other
