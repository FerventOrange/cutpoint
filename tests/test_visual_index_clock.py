"""#2098: a frame index cached before the picture reads of an MPEG-TS/PS counted on the file's
clock (#2097) holds frame times on the old clock for those recordings only. Readers serve it;
the builders make it again once (the full index only with CUDA) and it carries ``"clock":
"file"`` after. Any other index is used as it was.

No ffmpeg: ``probe`` and ``picture_lead`` are fakes, the encoder returns unit vectors.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import remap
from cutpoint import cache
from cutpoint.errors import FFmpegError
from cutpoint.events import visual as V
from cutpoint.events.common import Source

CLOCK = V.CLOCK_MARK
OLD = {"mode": "keyframes"}  # an index written before the marker
NEW = {"mode": "keyframes", "clock": "file"}


class Env:
    """What the fakes answer, and what they were asked."""

    def __init__(self) -> None:
        self.container, self.vcodec, self.lead = "mpegts", "h264", 0.0
        self.raises: Exception | None = None
        self.asked: list[tuple[str, bool]] = []
        self.decoded = 0


@pytest.fixture
def env(monkeypatch) -> Env:
    e = Env()

    def probe(path):
        e.asked.append(("probe", False))
        if e.raises is not None:
            raise e.raises
        return SimpleNamespace(container=e.container, vcodec=e.vcodec, width=1920, height=1080)

    def lead(path, keyframes=False):
        e.asked.append(("lead", keyframes))
        return e.lead

    def frames(path, marks, width, height, spacing):
        e.decoded += 1
        for m in marks:
            yield m, m, np.zeros((height, width, 3), np.uint8)

    monkeypatch.setattr(V, "probe", probe)
    monkeypatch.setattr(V, "picture_lead", lead)
    monkeypatch.setattr(V, "keyframe_spacing", lambda p: 5.0)
    monkeypatch.setattr(V, "_light_frames", frames)
    return e


class Encoder:
    def embed(self, frames: np.ndarray, batch: int = 32, centre: bool = False) -> np.ndarray:
        out = np.zeros((len(frames), 1 if centre else 3, 768), np.float32)
        out[..., 0] = 1.0
        return out


def source(tmp_path: Path) -> Source:
    (tmp_path / "cache" / "a").mkdir(parents=True)
    return Source(tmp_path / "a.ts", 30.0, tmp_path / "cache" / "a", [])


def write(path: Path, t: list[float], crops: int, meta: dict) -> None:
    np.savez_compressed(
        path,
        t=np.array(t, np.float32),
        emb=np.zeros((len(t), crops, 768), np.float16),
        det=np.zeros((0, 7), np.float32),
        box_emb=np.zeros((0, 768), np.float16),
        box_idx=np.zeros(0, np.int64),
    )
    cache.save_json(path.with_suffix(".json"), meta)


def light_index(src: Source, meta: dict, t: list[float] | None = None) -> Path:
    path = V.light_cache_path(src)
    t = t or [5.0, 15.0, 25.0]
    write(path, t, 1, {**meta, "done": t})
    return path


def full_index(src: Source, meta: dict) -> Path:
    path = V.cache_path(src, V.VisualParams())
    write(path, [1.0, 2.0], 3, meta)
    return path


# ------------------------------------------------------------------------- the predicate
@pytest.mark.parametrize(
    ("container", "lead", "codec", "light", "full"),
    [
        ("mov,mp4,m4a,3gp,3g2,mj2", 1.0, "mpeg2video", False, False),  # not a TS: untouched
        ("matroska,webm", 1.0, "vp9", False, False),
        ("mpegts", 0.0, "h264", False, False),  # the picture starts with the file
        ("mpegts", 0.0, "hevc", False, False),
        ("mpegts", 0.0, "mpeg2video", True, False),  # seeks of the light index differ
        ("mpegts", 0.4, "h264", True, True),  # the picture starts late
        ("mpeg", 0.4, "mpeg2video", True, True),
    ],
)
def test_which_sources_have_an_old_clock(env, container, lead, codec, light, full) -> None:
    env.container, env.lead, env.vcodec = container, lead, codec
    assert V._old_clock(Path("a.ts"), OLD, True) is light
    assert V._old_clock(Path("a.ts"), OLD, False) is full
    assert V._old_clock(Path("a.ts"), NEW, True) is False


def test_the_full_index_asks_for_the_lead_of_the_pass_it_was_made_with(env) -> None:
    env.lead = 0.4
    V._old_clock(Path("a.ts"), {"mode": "fps=1"}, False)
    V._old_clock(Path("a.ts"), {"mode": "keyframes+fps=1 gaps"}, False)
    assert [a for a in env.asked if a[0] == "lead"] == [("lead", False), ("lead", True)]


def test_a_marked_index_costs_no_probe(env) -> None:
    assert V._old_clock(Path("a.ts"), NEW, False) is False
    assert env.asked == []


# ------------------------------------------------------------------------- the readers
def test_the_readers_serve_an_index_on_the_old_clock_without_a_probe(tmp_path, env) -> None:
    """A reader cannot rebuild, and a frame off beats no index (rerank, look_for, crash)."""
    env.lead = 0.4
    src = source(tmp_path)
    light_index(src, {})
    full_index(src, OLD)
    assert V.load_visual_light(src) is not None and V.load_visual(src) is not None
    assert env.asked == []


def test_a_probe_follows_source_remap(tmp_path, env, home, monkeypatch) -> None:
    """#2099 F1: the cache key reads the remapped file, so does the clock check."""
    old, new = tmp_path / "old", tmp_path / "new"
    new.mkdir()
    for name in ("a.mp4", "a.ts"):
        (new / name).write_bytes(b"x")  # the remap applies where its target exists
    remap(home, monkeypatch, old, new)
    seen: list[Path] = []
    real = V.probe
    monkeypatch.setattr(V, "probe", lambda p: (seen.append(Path(p)), real(p))[1])
    env.container = "mov,mp4,m4a,3gp,3g2,mj2"
    assert V._old_clock(old / "a.mp4", OLD, True) is False
    env.container, env.lead = "mpegts", 0.4
    assert V._old_clock(old / "a.ts", OLD, False) is True
    assert seen == [new / "a.mp4", new / "a.ts"]


# ------------------------------------------------------------------------- the light index
def test_an_unaffected_light_index_is_a_hit_and_stays_as_it_was(tmp_path, env) -> None:
    env.container = "mov,mp4,m4a,3gp,3g2,mj2"
    src = source(tmp_path)
    path = light_index(src, {})
    before = (path.read_bytes(), path.with_suffix(".json").read_bytes())
    assert V.compute_light(src, Encoder(), []) is not None
    assert env.decoded == 0
    assert (path.read_bytes(), path.with_suffix(".json").read_bytes()) == before


def test_an_affected_light_index_is_replaced_whole_once(tmp_path, env, caplog) -> None:
    env.lead = 0.4
    src = source(tmp_path)
    light_index(src, {}, [4.0, 14.0, 24.0])  # old times differ from the new marks
    with caplog.at_level(logging.INFO, logger=V.logger.name):
        data = V.compute_light(src, Encoder(), [])
    assert data is not None and env.decoded == 1
    assert data.t.tolist() == [5.0, 15.0, 25.0]  # none of the old entries stays
    assert data.meta["done"] == [5.0, 15.0, 25.0]
    assert data.meta["clock"] == CLOCK
    assert V.load_visual_light(src).meta["clock"] == CLOCK  # type: ignore[union-attr]
    infos = [r for r in caplog.records if r.levelno == logging.INFO and "old clock" in r.message]
    assert len(infos) == 1 and "a.ts: frame index made again" in infos[0].message
    V.compute_light(src, Encoder(), [])  # now a normal hit
    assert env.decoded == 1


def test_a_marked_light_index_of_an_affected_source_is_a_hit(tmp_path, env) -> None:
    env.lead = 0.4
    src = source(tmp_path)
    light_index(src, {"clock": "file"})
    V.compute_light(src, Encoder(), [])
    assert env.decoded == 0 and env.asked == []


def test_a_probe_that_fails_keeps_the_light_index(tmp_path, env, caplog) -> None:
    env.raises = FFmpegError("gone")
    src = source(tmp_path)
    light_index(src, {})
    with caplog.at_level(logging.DEBUG, logger=V.logger.name):
        data = V.compute_light(src, Encoder(), [])
    assert data is not None and data.t.tolist() == [5.0, 15.0, 25.0] and env.decoded == 0
    assert any(r.levelno == logging.DEBUG and "kept" in r.message for r in caplog.records)
    assert not [r for r in caplog.records if r.levelno > logging.DEBUG]


# ------------------------------------------------------------------------- the full index
def test_an_unaffected_full_index_is_a_hit_and_stays_as_it_was(tmp_path, env) -> None:
    env.container = "matroska,webm"
    src = source(tmp_path)
    path = full_index(src, {"mode": "fps=1"})
    before = (path.read_bytes(), path.with_suffix(".json").read_bytes())
    params = V.VisualParams()
    assert V.load_visual(src) is not None and V._cached(src, params)
    assert not V._redo_clock(src, params)
    assert (path.read_bytes(), path.with_suffix(".json").read_bytes()) == before


def test_an_affected_full_index_is_made_again_and_then_marked(tmp_path, env, caplog) -> None:
    env.lead = 0.4
    src = source(tmp_path)
    params = V.VisualParams()
    full_index(src, OLD)
    with caplog.at_level(logging.INFO, logger=V.logger.name):
        assert V._redo_clock(src, params, note=True)
    assert len([r for r in caplog.records if "old clock" in r.message]) == 1
    full_index(src, NEW)
    assert V.load_visual(src) is not None and not V._redo_clock(src, params)


def test_compute_visual_writes_the_marker(tmp_path, env, monkeypatch) -> None:
    """#2099 F2: without it every run with CUDA would run the CLIP pass of an affected TS again."""
    one = V.VisualData(
        t=np.array([1.0], np.float32),
        emb=np.zeros((1, 3, 768), np.float16),
        det=np.zeros((0, 7), np.float32),
    )
    acc = SimpleNamespace(ts=[1.0], gpu_s=0.0, data=lambda: one)
    monkeypatch.setattr(V, "_visual_pass", lambda *a: (acc, [1.0]))
    monkeypatch.setattr(V, "drop_light", lambda s: None)
    env.lead = 0.4
    src = source(tmp_path)
    params = V.VisualParams()
    assert V.compute_visual(src, object(), params) is not None  # type: ignore[arg-type]
    meta = cache.load_json(V.cache_path(src, params).with_suffix(".json"))
    assert meta["clock"] == CLOCK
    assert V._cached(src, params) and not V._redo_clock(src, params)


def test_a_probe_that_fails_keeps_the_full_index(tmp_path, env, caplog) -> None:
    env.raises = OSError("moved")
    src = source(tmp_path)
    params = V.VisualParams()
    full_index(src, OLD)
    with caplog.at_level(logging.DEBUG, logger=V.logger.name):
        assert not V._redo_clock(src, params) and V._cached(src, params)
    assert any(r.levelno == logging.DEBUG for r in caplog.records)


def test_without_cuda_an_old_full_index_is_still_cached_and_used(tmp_path, env) -> None:
    """The layer cannot run without CUDA (analyze plans visual_light instead): what it asks
    (_has_visual, in _drop_gone, and compute_visual without models) must keep the index."""
    from cutpoint.events import pipeline  # noqa: PLC0415

    env.lead = 0.4
    src = source(tmp_path)
    full_index(src, OLD)
    assert pipeline._has_visual(src, None)
    assert V.compute_visual(src, None, V.VisualParams()) is not None
    assert V.light_todo(src, []) == []  # the old full index still stands in for the light one
    assert env.asked == []


@pytest.mark.parametrize(
    ("redo", "force", "rebuilt"), [(False, False, 0), (True, False, 1), (False, True, 1)]
)
def test_an_old_full_index_is_made_again_only_where_cuda_runs_the_layer(
    tmp_path, env, monkeypatch, caplog, redo, force, rebuilt
) -> None:
    """#2099 F5: `cutpoint events` plans the layer without CUDA; CLIP on the CPU would take an
    hour per hour of footage to correct a label about one frame off."""
    made: list[str] = []
    monkeypatch.setattr(V, "VisualModels", lambda **kw: SimpleNamespace(device="x", close=int))
    monkeypatch.setattr(V, "text_embeddings", lambda *a, **k: None)
    monkeypatch.setattr(V, "compute_visual", lambda s, *a, **k: made.append(s.name) or True)
    env.lead = 0.4
    src = source(tmp_path)
    path = full_index(src, OLD)
    before = (path.read_bytes(), path.with_suffix(".json").read_bytes())
    with caplog.at_level(logging.INFO, logger=V.logger.name):
        stats = V.run_layer([src], V.VisualParams(), force=force, redo=redo)
    assert len(made) == rebuilt and stats["cached"] == 1 - rebuilt
    assert bool([r for r in caplog.records if "old clock" in r.message]) is (redo and not force)
    assert (path.read_bytes(), path.with_suffix(".json").read_bytes()) == before


def test_the_versions_are_not_bumped() -> None:
    """Every other index stays valid: the clock is a marker, not a version."""
    assert (V.VISUAL_VERSION, V.LIGHT_VERSION) == (2, 1)
