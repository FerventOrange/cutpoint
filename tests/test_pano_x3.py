"""Insta360 X3 file naming: grouping camera files into clips by name only."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import remap
from cutpoint import insta360
from cutpoint.pano import x3


def test_group_files_pairs_files_by_recording_and_ignores_other_names() -> None:
    names = [
        "VID_20260101_100000_00_001.insv",  # 5.7K clip: both lenses and the proxy
        "VID_20260101_100000_10_001.insv",
        "LRV_20260101_100000_11_001.lrv",
        "VID_20260101_110000_00_002.insv",  # 4K clip: one lens and the proxy
        "LRV_20260101_110000_11_002.lrv",
        "LRV_20260101_120000_11_003.lrv",  # a proxy without its _00_.insv
        "VID_20260101_130000_00_004.INSV",  # upper-case extension
        "notes.txt",
        "VID_20260101_100000_00_001.mp4",
        "IMG_0001.insv",  # not a camera name
    ]
    got = x3.group_files(Path(n) for n in names)
    one, two, three, four = "001", "002", "003", "004"
    assert sorted(got) == [one, two, three, four]
    assert {n: sorted(k for k in g if k.startswith(("lens", "lrv"))) for n, g in got.items()} == {
        one: ["lens00", "lens10", "lrv"],
        two: ["lens00", "lrv"],
        three: ["lrv"],
        four: ["lens00"],
    }
    assert got[one]["date"] == "20260101" and got[one]["time"] == "100000"
    assert got[one]["num"] == "001"
    assert got[four]["lens00"] == Path("VID_20260101_130000_00_004.INSV")


SAME_NUMBER = [  # two recordings numbered 029: a formatted card, a second camera, merged days
    "VID_20240831_194807_00_029.insv",
    "LRV_20240831_194807_01_029.lrv",
    "VID_20260122_132929_00_029.insv",
    "VID_20260122_132929_10_029.insv",
    "LRV_20260122_132929_11_029.lrv",
]


def test_group_files_keeps_two_recordings_with_one_number_apart() -> None:
    got = x3.group_files(Path(n) for n in SAME_NUMBER)
    assert got == {
        "20240831_194807_029": {
            "date": "20240831", "time": "194807", "num": "029",
            "lens00": Path(SAME_NUMBER[0]), "lrv": Path(SAME_NUMBER[1]),
        },
        "20260122_132929_029": {
            "date": "20260122", "time": "132929", "num": "029",
            "lens00": Path(SAME_NUMBER[2]), "lens10": Path(SAME_NUMBER[3]),
            "lrv": Path(SAME_NUMBER[4]),
        },
    }  # fmt: skip


def _clip(insv00: str) -> x3.X3Clip:
    """A clip as an older pano.json has it: the id is the bare number."""
    return x3.X3Clip(clip_id=insv00[-8:-5], start_local="t", mode="4k", lrv=None, insv=[insv00])


def test_assign_ids_gives_a_shared_number_the_long_ids_and_keeps_the_others() -> None:
    old, new = _clip(SAME_NUMBER[0]), _clip(SAME_NUMBER[2])
    other = _clip("VID_20260122_133938_00_030.insv")
    foreign = x3.X3Clip(clip_id="007", start_local="t", mode="4k", lrv=None, insv=["a.insv"])
    x3.assign_ids([old, new, other, foreign])
    assert [c.clip_id for c in (old, new, other, foreign)] == [
        "20240831_194807_029", "20260122_132929_029", "030", "007",
    ]  # fmt: skip
    x3.assign_ids([new, other])  # one recording per number: the numbers again
    assert (new.clip_id, other.clip_id) == ("029", "030")


def test_select_takes_ids_and_unambiguous_numbers_and_rejects_shared_ones() -> None:
    from cutpoint.jsonout import ArgumentError  # noqa: PLC0415

    old, new = _clip(SAME_NUMBER[0]), _clip(SAME_NUMBER[2])
    other = _clip("VID_20260122_133938_00_030.insv")
    clips = [old, new, other]
    assert old.number == new.number == "029"
    assert x3.duplicate_numbers(clips) == {"029": ["20240831_194807_029", "20260122_132929_029"]}
    assert x3.select(clips, ["030"], "--clips") == [other]
    # the long id selects one recording, also while its clip id is still the bare number
    assert x3.select(clips, ["20260122_132929_029", "999"], "--clips") == [new]
    with pytest.raises(ArgumentError, match="20240831_194807_029, 20260122_132929_029"):
        x3.select(clips, ["029"], "--clips")
    x3.assign_ids(clips)
    with pytest.raises(ArgumentError, match="name one by its id"):
        x3.select(clips, ["029"], "--only")
    assert x3.select(clips, [new.clip_id], "--only") == [new]


def test_parse_name_normalises_kind_and_extension() -> None:
    assert insta360.parse_name("vid_20260101_100000_10_007.INSV") == {
        "kind": "VID", "date": "20260101", "time": "100000", "lens": "10", "num": "007",
        "ext": "insv",
    }  # fmt: skip
    assert insta360.parse_name("VID_20260101_100000_00_001.mp4") is None


def test_imu_source_finds_the_00_file_of_any_file_of_the_clip(tmp_path: Path) -> None:
    for name in ("VID_20260101_100000_00_001.insv", "LRV_20260101_100000_11_001.lrv"):
        (tmp_path / name).write_bytes(b"x")
    assert insta360.imu_source(tmp_path / "LRV_20260101_100000_11_001.lrv") == (
        tmp_path / "VID_20260101_100000_00_001.insv"
    )
    assert insta360.imu_source(tmp_path / "LRV_20260101_120000_11_002.lrv") is None  # no _00_
    assert insta360.imu_source(tmp_path / "clip.mp4") is None


@pytest.fixture
def camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A card with a 5.7K clip, a 4K clip and a proxy without its lens file; ffprobe and
    the trailer reader replaced. Returns the folder and the paths probed / read."""
    folder = tmp_path / "card"
    folder.mkdir()
    sizes = {
        "VID_20260101_100000_00_001.insv": 300, "VID_20260101_100000_10_001.insv": 200,
        "LRV_20260101_100000_11_001.lrv": 10, "VID_20260101_110000_00_002.insv": 400,
        "LRV_20260101_110000_11_002.lrv": 10, "LRV_20260101_120000_11_003.lrv": 10,
    }  # fmt: skip
    for name, size in sizes.items():
        (folder / name).write_bytes(b"x" * size)
    probed: list[str] = []
    read: list[str] = []

    def probe(path: Path) -> dict:
        probed.append(Path(path).name)
        if Path(path).suffix == ".lrv":
            return {"width": 736, "height": 368, "nb_frames": "300", "avg_frame_rate": "30000/1001",
                    "duration": "10.01"}  # fmt: skip
        return {"width": 2880, "height": 2880, "nb_frames": "301", "avg_frame_rate": "30000/1001"}

    def trailer(insv00: Path) -> dict:
        read.append(insv00.name)
        return {"camera": "Insta360 X3"}

    monkeypatch.setattr(x3, "probe_video_stream", probe)
    monkeypatch.setattr(x3, "read_trailer_meta", trailer)
    return folder, probed, read


def test_scan_pairs_and_probes_each_clip_and_caches_the_results(home, camera, caplog) -> None:
    folder, probed, read = camera

    clips = x3.scan(folder)

    assert [c.clip_id for c in clips] == ["001", "002"]  # 003 has no _00_.insv
    assert "clip 003: no _00_.insv" in caplog.text
    first, second = clips
    assert first.mode == "5.7k" and second.mode == "4k"
    assert [Path(p).name for p in first.insv] == [
        "VID_20260101_100000_00_001.insv", "VID_20260101_100000_10_001.insv",
    ]  # fmt: skip
    assert first.source == str(folder / "LRV_20260101_100000_11_001.lrv")
    assert first.start_local == "2026-01-01T10:00:00"
    assert (first.width, first.height) == (2880, 2880)  # the lens file's size
    assert (first.frames, first.duration) == (300, 10.01)  # the proxy's timing
    assert first.fps == pytest.approx(30000 / 1001)
    assert first.bytes_insv == 500
    assert first.meta == {"camera": "Insta360 X3"}

    probed.clear()
    read.clear()
    again = x3.scan(folder)
    assert probed == [] and read == []  # both cached per clip
    assert [c.to_json() for c in again] == [c.to_json() for c in clips]


def test_scan_finds_a_moved_folder_through_source_remap(
    home, camera, tmp_path, monkeypatch
) -> None:
    folder, probed, _ = camera
    old = tmp_path / "old-card"  # the card's old place
    folder.rename(old)
    before = x3.scan(old)
    old.rename(tmp_path / "new-card")  # moved: the old path is gone
    remap(home, monkeypatch, old, tmp_path / "new-card")
    probed.clear()

    clips = x3.scan(old)

    assert probed == []  # the cache of the original paths hits
    assert [c.to_json() for c in clips] == [c.to_json() for c in before]
    assert clips[0].source == str(old / "LRV_20260101_100000_11_001.lrv")  # recorded paths
    assert all(str(old) in p for c in clips for p in [*c.insv, c.source])


def test_scan_reads_an_unmoved_folder_even_when_its_remap_target_exists(
    home, camera, tmp_path, monkeypatch
) -> None:
    folder, _, _ = camera
    backup = tmp_path / "backup"
    backup.mkdir()
    (backup / "VID_20260101_100000_00_001.insv").write_bytes(b"x" * 300)  # fewer files
    remap(home, monkeypatch, folder, backup)

    clips = x3.scan(folder)

    assert [c.clip_id for c in clips] == ["001", "002"]


def test_scan_of_a_moved_folder_skips_files_in_source_remap_exclude(
    home, camera, tmp_path, monkeypatch, caplog
) -> None:
    folder, _, _ = camera
    old = tmp_path / "old-card"
    folder.rename(tmp_path / "new-card")
    remap(home, monkeypatch, old, tmp_path / "new-card", exclude=["*_002.*"])

    clips = x3.scan(old)

    assert [c.clip_id for c in clips] == ["001"]
    assert "Skipping" in caplog.text and "source_remap_exclude" in caplog.text


def test_scan_of_a_moved_folder_without_a_remap_fails_as_before(home, tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Not a folder"):
        x3.scan(tmp_path / "old-card")


def test_scan_of_an_unmoved_folder_ignores_a_remap_that_does_not_match(
    home, camera, tmp_path, monkeypatch
) -> None:
    folder, _, _ = camera
    before = [c.to_json() for c in x3.scan(folder)]
    remap(home, monkeypatch, tmp_path / "elsewhere", tmp_path / "nowhere")
    assert [c.to_json() for c in x3.scan(folder)] == before


def test_scan_does_not_cache_a_failed_probe(home, camera, monkeypatch) -> None:
    folder, probed, _ = camera
    monkeypatch.setattr(x3, "probe_video_stream", lambda path: probed.append(path) or {})
    [clip, _] = x3.scan(folder, with_meta=False)
    assert (clip.width, clip.frames, clip.fps) == (0, 0, pytest.approx(30000 / 1001))
    probed.clear()
    x3.scan(folder, with_meta=False)
    assert probed  # retried on the next run


def test_scan_records_an_unreadable_trailer(home, camera, monkeypatch, caplog) -> None:
    folder, _, _ = camera

    def broken(insv00: Path) -> dict:
        raise Exception("bad trailer")

    monkeypatch.setattr(x3, "read_trailer_meta", broken)
    clips = x3.scan(folder)
    assert clips[0].meta == {"error": "bad trailer"}
    assert "trailer unreadable (bad trailer)" in caplog.text


def test_an_unreadable_trailer_is_read_again_next_run(home, camera, monkeypatch) -> None:
    """A210: a failed trailer read (a network share hiccup) is not cached, and an older
    cache file holding one is read again."""
    folder, _, _ = camera
    calls: list[Path] = []

    def broken(insv00: Path) -> dict:
        calls.append(insv00)
        raise Exception("bad trailer")

    monkeypatch.setattr(x3, "read_trailer_meta", broken)
    [clip, *_] = x3.scan(folder)
    mpath = x3.cache.source_dir(Path(clip.source)) / f"x3-meta-v{x3.META_VERSION}.json"
    assert not mpath.exists()
    x3.cache.save_json(mpath, {"error": "an older run's failure"})
    monkeypatch.setattr(x3, "read_trailer_meta", lambda insv00: {"camera": "synthetic"})
    [clip, *_] = x3.scan(folder)
    assert clip.meta == {"camera": "synthetic"}
    assert x3.cache.load_json(mpath) == {"camera": "synthetic"}


def test_scan_refuses_a_missing_or_foreign_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Not a folder"):
        x3.scan(tmp_path / "missing")
    (tmp_path / "clip.mp4").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="No Insta360"):
        x3.scan(tmp_path)


def test_read_trailer_meta_reads_the_two_lens_calibration(monkeypatch) -> None:
    offset = [2, 1450.0, 2960.0, 2970.0, 0.1, 0.2, 0.3, 1451.0, 8930.0, 2975.0, 180.1, 0.4, 0.5,
              11904, 5952]  # fmt: skip
    metadata = {"offset": offset, "serial_number": "IAQEB1234", "fw_version": "v1.0.40"}

    class Parser:
        camera, model = "Insta360", "X3"

        def __init__(self, path: str) -> None:
            self.path = path

        def telemetry(self) -> list[dict]:
            return [{"Default": {"Metadata": metadata}}]

    monkeypatch.setitem(sys.modules, "telemetry_parser", SimpleNamespace(Parser=Parser))

    meta = x3.read_trailer_meta(Path("VID_20260101_100000_00_001.insv"))

    assert meta["camera"] == "Insta360 X3"
    assert meta["firmware"] == "v1.0.40"
    assert "serial" not in meta and "IAQEB1234" not in str(meta)  # #1085: project files get shared
    lenses = meta["calibration"]["lenses"]
    assert lenses[0] == {"radius": 1450.0, "cx": 2960.0, "cy": 2970.0, "yaw": 0.1,
                         "pitch": 0.2, "roll": 0.3}  # fmt: skip
    assert lenses[1]["yaw"] == 180.1
    assert meta["calibration"]["sensor"] == [11904, 5952]


def test_probe_video_stream_is_empty_when_ffprobe_fails(monkeypatch) -> None:
    from cutpoint import errors, ffmpeg_utils  # noqa: PLC0415

    def fail(*a, **k):
        raise errors.FFmpegError("ffprobe failed")

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", fail)
    assert x3.probe_video_stream(Path("broken.insv")) == {}


def test_scan_pairs_each_recording_of_a_shared_number_with_its_own_files(
    home, tmp_path, monkeypatch, caplog
) -> None:
    """A207: the second 029 no longer takes the first one's lens files or proxy."""
    folder = tmp_path / "card"
    folder.mkdir()
    for name in SAME_NUMBER:
        (folder / name).write_bytes(b"x")
    monkeypatch.setattr(x3, "probe_video_stream", lambda path: {})
    clips = x3.scan(folder, with_meta=False)
    assert [(c.clip_id, c.mode) for c in clips] == [
        ("20240831_194807_029", "4k"),
        ("20260122_132929_029", "5.7k"),
    ]
    assert [Path(c.lrv).name for c in clips if c.lrv] == [SAME_NUMBER[1], SAME_NUMBER[4]]
    assert [[Path(p).name for p in c.insv] for c in clips] == [SAME_NUMBER[:1], SAME_NUMBER[2:4]]


def test_pano_json_carries_no_camera_serial_forward(tmp_path: Path) -> None:
    """#1085: a trailer's serial is not written, and one an older scan stored is dropped
    when pano.json is rewritten (the other trailer fields stay)."""
    import json  # noqa: PLC0415

    from cutpoint.pano import project  # noqa: PLC0415

    meta = {"camera": "Insta360 X3", "firmware": "v1.0.40", "serial": "IAQEB1234"}
    old = x3.X3Clip(
        clip_id="001", start_local="2026-01-01T10:00:00", mode="5.7k", lrv=None,
        insv=["VID_20260101_100000_00_001.insv"], meta=dict(meta),
    )  # fmt: skip
    (tmp_path / "pano.json").write_text(
        json.dumps({"version": 1, "clips": [old.to_json()]}), encoding="utf-8"
    )
    assert project.load(tmp_path)  # an old file still loads
    new = x3.X3Clip(
        clip_id="002", start_local="2026-01-01T11:00:00", mode="5.7k", lrv=None,
        insv=["VID_20260101_110000_00_002.insv"], meta=dict(meta),
    )  # fmt: skip
    path = project.save(tmp_path, [new])
    text = path.read_text(encoding="utf-8")
    assert "IAQEB1234" not in text and "serial" not in text
    clips = json.loads(text)["clips"]
    assert [c["meta"] for c in clips] == [{"camera": "Insta360 X3", "firmware": "v1.0.40"}] * 2


TWIN = "VID_20260301_101500_00_029.insv"  # one remote started both cameras on one count


def _twins(*folders: str) -> list[x3.X3Clip]:
    return [_clip(f"{f}/{TWIN}") for f in folders]


def test_two_cameras_with_one_stamp_and_number_get_their_folder_in_the_id() -> None:
    """#1106: the folder name where the two cameras' paths part tells them apart."""
    a, b = _twins("/x/camA/DCIM/Camera01", "/x/camB/DCIM/Camera01")
    other = _clip("/x/camA/DCIM/Camera01/VID_20260301_103000_00_030.insv")
    x3.assign_ids([b, other, a])
    assert (a.clip_id, b.clip_id, other.clip_id) == (
        "20260301_101500_029_cama", "20260301_101500_029_camb", "030",
    )  # fmt: skip
    assert (a.folder_tag, b.folder_tag, other.folder_tag) == ("_cama", "_camb", "")
    assert x3.same_stamp([a, b, other]) == {
        "20260301_101500_029": ["20260301_101500_029_cama", "20260301_101500_029_camb"]
    }
    assert x3.duplicate_numbers([a, b, other]) == {}  # same_stamp's, not warned twice
    third = _clip("/x/camA/VID_20250101_090000_00_029.insv")
    assert x3.duplicate_numbers([a, b, third]) == {
        "029": ["20250101_090000_029", "20260301_101500_029_cama", "20260301_101500_029_camb"]
    }


def test_folders_with_accented_names_keep_their_ascii_ids() -> None:
    """#1745: file names keep accents, but a clip id is stored and must not change on a rescan."""
    a, b = _twins("/x/Caf\u00e9", "/x/V\u00e9lo")
    x3.assign_ids([a, b])
    assert (a.clip_id, b.clip_id) == ("20260301_101500_029_cafe", "20260301_101500_029_velo")


def test_folder_tags_fall_back_to_a_path_hash_and_stay_the_same() -> None:
    a, b = _twins("/x/cam A", "/x/cam-a")  # every name slugs alike: a short path hash
    x3.assign_ids([a, b])
    assert a.clip_id != b.clip_id and len(a.folder_tag) == len(b.folder_tag) == 9
    again = _twins("/x/cam-a", "/x/cam A")
    x3.assign_ids(again)
    assert (again[1].clip_id, again[0].clip_id) == (a.clip_id, b.clip_id)
    win = _twins("D:\\cams\\left", "D:\\cams\\right")
    x3.assign_ids(win)
    assert [c.folder_tag for c in win] == ["_left", "_right"]


def test_a_single_camera_keeps_its_ids_and_stitch_names(home) -> None:
    from cutpoint.pano import project  # noqa: PLC0415

    old, new = _clip(SAME_NUMBER[0]), _clip(SAME_NUMBER[2])
    one = _clip(f"/x/cam/{TWIN}")
    same_folder = _clip(f"/x/cam/{TWIN}")  # one recording twice (two entries): no tag
    x3.assign_ids([old, new, one, same_folder])
    assert [c.clip_id for c in (old, new, one, same_folder)] == [
        "20240831_194807_029", "20260122_132929_029", "20260301_101500_029", "20260301_101500_029",
    ]  # fmt: skip
    assert x3.same_stamp([one, same_folder]) == {}
    assert project.sdk_output(one).name == "VID_20260301_101500_029.equirect.mp4"
    assert project.sdk_output(new).name == "VID_20260122_132929_029.equirect.mp4"


def test_two_cameras_with_one_stamp_get_their_own_stitch_and_clip(home) -> None:
    from cutpoint.pano import cli, project  # noqa: PLC0415

    a, b = _twins("/x/camA", "/x/camB")
    x3.assign_ids([a, b])
    assert project.sdk_output(a).name == "VID_20260301_101500_029_cama.equirect.mp4"
    assert project.sdk_output(b).name == "VID_20260301_101500_029_camb.equirect.mp4"
    clips = {project.norm(c.source): c for c in (a, b)}
    assert project.clip_for(clips, b.source) is b
    assert project.clip_for(clips, f"/moved/{TWIN}") is None  # by name alone: either camera
    seg = (12.0, 20.0, "jump", False, {})
    keys = {cli._plan_key(project.clip_for(clips, c.source).clip_id, *seg) for c in (a, b)}
    assert len(keys) == 2


def test_select_names_a_camera_by_its_tagged_id_and_refuses_the_bare_one() -> None:
    from cutpoint.jsonout import ArgumentError  # noqa: PLC0415

    a, b = _twins("/x/camA", "/x/camB")  # as fresh scans of two folders: ids "029"
    assert x3.select([a, b], ["20260301_101500_029_camb"], "--only") == [b]
    with pytest.raises(ArgumentError, match="date, time and clip number 20260301_101500_029"):
        x3.select([a, b], ["20260301_101500_029"], "--only")
    with pytest.raises(ArgumentError, match="029_cama, 20260301_101500_029_camb"):
        x3.select([a, b], ["029"], "--clips")


def test_one_recording_scanned_at_two_paths_is_not_two_cameras(home) -> None:
    """#1106 review: another drive letter (the same size and frames) or the folder in
    another case is one recording: no tag, no warning, the stitch name unchanged."""
    from cutpoint.pano import project  # noqa: PLC0415

    moved = _twins("E:/DCIM/Camera01", "F:/DCIM/Camera01")
    for c in moved:
        c.bytes_insv, c.frames = 4_000_000_000, 9000
    cased = _twins("D:/Videos/360", "d:/videos/360")  # not probed: the folders, case-folded
    for pair in (moved, cased):
        x3.assign_ids(pair)
        assert [c.clip_id for c in pair] == ["029", "029"]
        assert x3.same_stamp(pair) == {}
        assert project.sdk_output(pair[0]).name == "VID_20260301_101500_029.equirect.mp4"
    unprobed = _twins("E:/DCIM/Camera01", "F:/DCIM/Camera01")  # one copy's probe failed
    unprobed[0].bytes_insv, unprobed[0].frames = 4_000_000_000, 9000
    unprobed[1].bytes_insv = 4_000_000_000
    x3.assign_ids(unprobed)
    assert [c.clip_id for c in unprobed] == ["029", "029"]
    camb = _clip(f"/x/camB/{TWIN}")
    camb.bytes_insv, camb.frames = 3_900_000_000, 9000
    x3.assign_ids([*moved, camb])  # a real second camera: the drive copies share one tag
    assert [c.clip_id for c in (*moved, camb)] == [
        "20260301_101500_029_camera01", "20260301_101500_029_camera01", "20260301_101500_029_camb",
    ]  # fmt: skip


def _scanned(folder: str, name: str = TWIN, size: int = 1000, frames: int = 300) -> x3.X3Clip:
    c = _clip(f"{folder}/{name}")
    c.bytes_insv, c.frames = size, frames
    return c


def _entries(tmp_path: Path) -> list[dict]:
    import json  # noqa: PLC0415

    return json.loads((tmp_path / "pano.json").read_text(encoding="utf-8"))["clips"]


def test_rescan_from_another_root_leaves_one_entry(tmp_path: Path) -> None:
    """#1342: the same recording through another drive letter (same size and frames) updates
    its entry: one entry, the new path, the id kept."""
    from cutpoint.pano import project  # noqa: PLC0415

    project.save(tmp_path, [_scanned("D:/DCIM/Camera01")])
    project.save(tmp_path, [_scanned("E:/DCIM/Camera01")])
    (entry,) = _entries(tmp_path)
    assert entry["insv"] == [f"E:/DCIM/Camera01/{TWIN}"]
    assert entry["clip_id"] == "029"
    assert len(project.load(tmp_path)) == 1


def test_relative_path_is_not_resolved_against_the_current_folder(
    tmp_path: Path, monkeypatch
) -> None:
    """Two cameras' same-stamp recordings stay two when the working folder changes."""
    from cutpoint.pano import project  # noqa: PLC0415

    (tmp_path / "cardA").mkdir()
    (tmp_path / "cardB").mkdir()
    proj = tmp_path / "proj"
    monkeypatch.chdir(tmp_path / "cardA")
    project.save(proj, [_scanned("DCIM/Camera01", size=1000, frames=300)])
    monkeypatch.chdir(tmp_path)
    project.save(proj, [_scanned(str(tmp_path / "cardB/DCIM/Camera01"), size=2000, frames=450)])
    monkeypatch.chdir(tmp_path / "cardB")
    assert len(project.load(proj)) == 2
    project.save(proj, [])
    assert len(_entries(proj)) == 2


def test_rescan_with_another_case_leaves_one_entry(tmp_path: Path, monkeypatch) -> None:
    """A case-insensitive path (Windows) is one folder; with no size to compare it still merges."""
    from cutpoint.pano import project  # noqa: PLC0415

    monkeypatch.setattr(project, "path_key", lambda path, folder=None: path.lower())
    project.save(tmp_path, [_scanned("/x/DCIM/Camera01", size=0, frames=0)])
    project.save(tmp_path, [_scanned("/x/dcim/camera01", size=0, frames=0)])
    (entry,) = _entries(tmp_path)
    assert entry["insv"] == [f"/x/dcim/camera01/{TWIN}"]


def test_old_pano_json_with_duplicates_merges_and_keeps_meta(tmp_path: Path) -> None:
    import json  # noqa: PLC0415

    from cutpoint.pano import project  # noqa: PLC0415

    a, b = _scanned("D:/DCIM/Camera01"), _scanned("E:/DCIM/Camera01")
    a.meta, b.meta = {"camera": "X3", "orientation": {"yaw": 1}}, {"camera": "X3 new"}
    a.clip_id, b.clip_id = "20260301_101500_029_d", "20260301_101500_029_e"  # an old tagged pair
    (tmp_path / "pano.json").write_text(
        json.dumps({"version": 1, "clips": [a.to_json(), b.to_json()]}), encoding="utf-8"
    )
    assert len(project.load(tmp_path)) == 1  # loading merges, as saving does
    project.save(tmp_path, [])
    (entry,) = _entries(tmp_path)
    assert entry["clip_id"] == "029"
    assert entry["meta"] == {"camera": "X3 new", "orientation": {"yaw": 1}}


def test_same_stamp_recordings_of_two_cameras_stay_separate(tmp_path: Path) -> None:
    from cutpoint.pano import project  # noqa: PLC0415

    a = _scanned("/x/camA/DCIM/Camera01", size=1000, frames=300)
    b = _scanned("/x/camB/DCIM/Camera01", size=2000, frames=450)
    project.save(tmp_path, [a])
    project.save(tmp_path, [b])
    assert sorted(e["clip_id"] for e in _entries(tmp_path)) == [
        "20260301_101500_029_cama", "20260301_101500_029_camb",
    ]  # fmt: skip
    project.save(tmp_path, [_scanned("/y/camA/DCIM/Camera01", size=1000, frames=300)])
    ids = {e["clip_id"] for e in _entries(tmp_path)}  # camA's copies stay, as on main (R1)
    assert ids == {"20260301_101500_029_cama", "20260301_101500_029_camb"}


def test_merge_keeps_the_kept_entry_meta_and_the_old_one_when_new_has_none(tmp_path: Path) -> None:
    from cutpoint.pano import project  # noqa: PLC0415

    old = _scanned("D:/c")
    old.meta = {"orientation": {"yaw": 2}, "camera": "X3"}
    project.save(tmp_path, [old])
    project.save(tmp_path, [_scanned("E:/c")])  # a scan without metadata
    (entry,) = _entries(tmp_path)
    assert entry["meta"] == {"orientation": {"yaw": 2}, "camera": "X3"}


def test_two_camera_rescan_keeps_the_id_and_the_stitch_name(tmp_path: Path) -> None:
    """#1106: camera A rescanned from another drive letter keeps its id (the folder tag of
    two cameras' ids comes from the stored copies), also on load with only the new copy."""
    from cutpoint.pano import project  # noqa: PLC0415

    project.save(tmp_path, [_scanned("D:/DCIM/Camera01", size=1000, frames=300)])
    project.save(tmp_path, [_scanned("F:/DCIM/Camera01", size=2000, frames=450)])
    before = {c.insv[0][:2]: c for c in project.load(tmp_path).values()}
    ids = {k: c.clip_id for k, c in before.items()}
    names = {k: project.sdk_output(c).name for k, c in before.items()}
    project.save(tmp_path, [_scanned("E:/DCIM/Camera01", size=1000, frames=300)])
    after = {c.insv[0][:2]: c for c in project.load(tmp_path).values()}  # A stays twice, as on main
    assert after["D:"].clip_id == ids["D:"] and after["F:"].clip_id == ids["F:"]
    assert project.sdk_output(after["D:"]).name == names["D:"]
    assert after["E:"].clip_id == ids["D:"]  # the rescanned copy is camera A's too


def test_clip_for_matches_a_recordings_own_insv_files() -> None:
    from cutpoint.pano import project  # noqa: PLC0415

    lens0, lens1 = (
        "/x/cam/VID_20260301_101500_00_029.insv",
        "/x/cam/VID_20260301_101500_10_029.insv",
    )
    a = x3.X3Clip(
        clip_id="029", start_local="t", mode="5.7k", lrv="/x/cam/LRV_20260301_101500_11_029.lrv",
        insv=[lens0, lens1],
    )  # fmt: skip
    clips = {project.norm(a.source): a}
    assert project.clip_for(clips, a.source) is a  # the proxy, as before
    assert project.clip_for(clips, lens0) is a  # full path
    assert project.clip_for(clips, lens1) is a  # the second lens file
    assert project.clip_for(clips, "/moved/VID_20260301_101500_00_029.insv") is a  # name
    assert project.clip_for(clips, "/x/cam/VID_20260301_101500_00_030.insv") is None


def test_clip_for_takes_no_insv_name_two_cameras_share() -> None:
    from cutpoint.pano import project  # noqa: PLC0415

    a, b = _twins("/x/camA", "/x/camB")
    x3.assign_ids([a, b])
    clips = {project.norm(c.source): c for c in (a, b)}
    assert project.clip_for(clips, f"/x/camB/{TWIN}") is b  # the full path still decides
    assert project.clip_for(clips, f"/moved/{TWIN}") is None
