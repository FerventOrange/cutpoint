"""Media routes keep a project's folder check and source list briefly (#1014): a browser opens a
fragmented MP4 with hundreds of Range requests, and on a network share each folder check cost
~10 ms. Also the page's hints for a slow start: the project folder on a network drive, a
fragmented MP4."""

from __future__ import annotations

import shutil
import struct
import time
from pathlib import Path

import pytest

pytest.importorskip("httpx")
import sys

from fastapi.testclient import TestClient

from conftest import media_info, patch_ui
from cutpoint import projectdelete, stage, ui, winvol
from cutpoint.errors import FFmpegError

DATA = b"0123456789" * 100


@pytest.fixture
def stand_ins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    # never trash a real file: deletes move into a stand-in bin; never probe the host's trash
    monkeypatch.setattr(
        projectdelete.send2trash,
        "send2trash",
        lambda paths: [shutil.move(p, bin_ / f"{i}-{Path(p).name}") for i, p in enumerate(paths)],
    )
    monkeypatch.setattr(projectdelete, "trash_blocker", lambda items: None)
    patch_ui(monkeypatch, "probe", lambda path: media_info(Path(path), duration=10.0))


@pytest.fixture
def client(stand_ins: None, ui_client: TestClient) -> TestClient:
    """The shared ``ui_client``, made after the trash and probe stand-ins are in place."""
    return ui_client


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Counts of project folder checks and source listings."""
    calls = {"project_dir": 0, "entries": 0}
    real_dir, real_entries = ui.project_dir, ui.Sources.entries

    def project_dir(pid: str) -> Path:
        calls["project_dir"] += 1
        return real_dir(pid)

    def entries(self: ui.Sources, p: Path) -> list[dict]:
        calls["entries"] += 1
        return real_entries(self, p)

    patch_ui(monkeypatch, "project_dir", project_dir)
    monkeypatch.setattr(ui.Sources, "entries", entries)
    return calls


def make_project(client: TestClient, tmp_path: Path, data: bytes = DATA) -> tuple[str, str, Path]:
    """``(project id, source id, source file)`` of a project with one MP4 that plays as is."""
    folder = tmp_path / "footage"
    folder.mkdir()
    source = folder / "a.mp4"
    source.write_bytes(data)
    res = client.post("/api/projects", json={"name": "My Trip", "source": str(folder)})
    assert res.status_code == 200, res.text
    pid = res.json()["id"]
    sid = client.get(f"/api/projects/{pid}").json()["sources"][0]["id"]
    return pid, sid, source


def media_url(client: TestClient, pid: str, sid: str) -> str:
    return f"/api/projects/{pid}/sources/{sid}?t={client.headers['X-Cutpoint-Token']}"


def box(kind: bytes, body: bytes = b"") -> bytes:
    return struct.pack(">I", 8 + len(body)) + kind + body


def test_range_requests_within_the_ttl_check_the_folder_once(
    client: TestClient, tmp_path: Path, counted: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, sid, _ = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)  # within the TTL however slow the runner
    url = media_url(client, pid, sid)
    counted.update(project_dir=0, entries=0)
    for i in range(50):
        res = client.get(url, headers={"Range": f"bytes={i}-{i + 9}"})
        assert (res.status_code, res.content) == (206, DATA[i : i + 10])
    assert counted == {"project_dir": 1, "entries": 1}


def test_after_the_ttl_the_folder_is_checked_again(
    client: TestClient, tmp_path: Path, counted: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, sid, _ = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 0.0)
    counted.update(project_dir=0, entries=0)
    for _ in range(3):
        assert client.get(media_url(client, pid, sid)).status_code == 200
    assert counted["project_dir"] == 3


def test_per_request_cost_drops_with_a_slow_folder_check(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The measured share: ~13 ms per folder check and listing. Kept, N Range requests pay it once
    per ``MEDIA_LOOKUP_S`` instead of N times (600 requests: ~16 s before)."""
    pid, sid, _ = make_project(client, tmp_path)
    url = media_url(client, pid, sid)
    real_dir = ui.project_dir
    slept: list[float] = []

    def slow(pid: str) -> Path:
        time.sleep(0.013)
        slept.append(0.013)
        return real_dir(pid)

    patch_ui(monkeypatch, "project_dir", slow)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)  # a slow runner takes over 2 s for n
    n = 200
    for i in range(n):
        assert client.get(url, headers={"Range": f"bytes={i}-{i}"}).status_code == 206
    assert len(slept) == 1  # n x 13 ms = 2.6 s of folder checks before; 13 ms now
    assert sum(slept) < n * 0.013 / 100


def director_url(client: TestClient, pid: str, sid: str, name: str = "none") -> str:
    token = client.headers["X-Cutpoint-Token"]
    return f"/api/projects/{pid}/sources/{sid}/director/{name}?t={token}"


def test_director_preview_requests_within_the_ttl_check_the_folder_once(
    client: TestClient, tmp_path: Path, counted: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 360 director preview plays as a proxy too, in many Range requests (#1020)."""
    pid, sid, _ = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)  # within the TTL however slow the runner
    counted.update(project_dir=0, entries=0)
    for _ in range(20):  # no preview of this flat project: 404 after the lookup
        assert client.get(director_url(client, pid, sid)).status_code == 404
    assert counted == {"project_dir": 1, "entries": 1}
    assert client.get(media_url(client, pid, sid)).status_code == 200  # the same kept answer
    assert counted == {"project_dir": 1, "entries": 1}


def test_director_previews_of_a_deleted_project_are_409_then_404(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, sid, _ = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)
    assert client.get(media_url(client, pid, sid)).status_code == 200  # kept now
    p = ui.projects_dir() / pid
    ui.DELETING.add(p)
    try:
        assert client.get(director_url(client, pid, sid)).status_code == 409
    finally:
        ui.DELETING.discard(p)
    res = client.request("DELETE", f"/api/projects/{pid}", json={"permanent": True})
    assert res.status_code == 200, res.text
    res = client.get(director_url(client, pid, sid))
    assert (res.status_code, res.json()["detail"]) != (404, "director preview is not ready")
    assert res.status_code == 404


def test_an_unknown_project_is_404_and_a_new_one_is_found_at_once(
    client: TestClient, tmp_path: Path
) -> None:
    token = client.headers["X-Cutpoint-Token"]
    assert client.get(f"/api/projects/nope/sources/abc?t={token}").status_code == 404
    pid, sid, _ = make_project(client, tmp_path)
    assert client.get(f"/api/projects/{pid}/sources/abc?t={token}").status_code == 404
    assert client.get(media_url(client, pid, sid)).status_code == 200


def test_a_project_being_deleted_is_409_even_while_kept(client: TestClient, tmp_path: Path) -> None:
    pid, sid, _ = make_project(client, tmp_path)
    url = media_url(client, pid, sid)
    assert client.get(url).status_code == 200  # kept now
    p = ui.projects_dir() / pid
    ui.DELETING.add(p)
    try:
        assert client.get(url).status_code == 409
        window = (
            f"/api/projects/{pid}/sources/{sid}/window/0-100?t={client.headers['X-Cutpoint-Token']}"
        )
        assert client.get(window).status_code == 409
    finally:
        ui.DELETING.discard(p)


def test_a_project_deleted_in_the_app_is_404_at_once(client: TestClient, tmp_path: Path) -> None:
    pid, sid, _ = make_project(client, tmp_path)
    url = media_url(client, pid, sid)
    assert client.get(url).status_code == 200  # kept now
    res = client.request("DELETE", f"/api/projects/{pid}", json={"permanent": True})
    assert res.status_code == 200, res.text
    assert client.get(url).status_code == 404


def test_a_project_deleted_outside_the_app_is_404_after_the_ttl(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guarantee: an outside delete shows within ``MEDIA_LOOKUP_S`` (2 s)."""
    pid, sid, _ = make_project(client, tmp_path)
    url = media_url(client, pid, sid)
    assert client.get(url).status_code == 200
    shutil.rmtree(ui.projects_dir() / pid)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 0.0)  # the TTL passed
    assert client.get(url).status_code == 404


def test_the_kept_answer_is_per_projects_folder(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, sid, _ = make_project(client, tmp_path)
    url = media_url(client, pid, sid)
    assert client.get(url).status_code == 200
    other = tmp_path / "other-projects"
    other.mkdir()
    patch_ui(monkeypatch, "projects_dir", lambda: other)
    assert client.get(url).status_code == 404


def window_url(client: TestClient, pid: str, sid: str) -> str:
    token = client.headers["X-Cutpoint-Token"]
    return f"/api/projects/{pid}/sources/{sid}/window/0-100?t={token}"


@pytest.fixture
def stat_keys(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The source paths :meth:`Media.key` (one stat of the source) was asked for."""
    asked: list[str] = []
    real = ui.Media.key

    def key(path: Path) -> str | None:
        asked.append(str(path))
        return real(path)

    monkeypatch.setattr(ui.Media, "key", staticmethod(key))
    return asked


def test_window_requests_within_the_ttl_stat_the_source_once(
    client: TestClient, tmp_path: Path, stat_keys: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1030: no window proxy is ready, so each request also asks the status: still one stat."""
    pid, sid, source = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)  # within the TTL however slow the runner
    stat_keys.clear()
    for _ in range(20):
        assert client.get(window_url(client, pid, sid)).status_code == 409  # not ready
    assert [Path(x) for x in stat_keys] == [source]


def test_a_window_request_after_the_ttl_stats_the_source_again(
    client: TestClient, tmp_path: Path, stat_keys: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, sid, source = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)
    stat_keys.clear()
    assert client.get(window_url(client, pid, sid)).status_code == 409
    assert client.get(window_url(client, pid, sid)).status_code == 409
    assert len(stat_keys) == 1
    source.write_bytes(DATA + b"changed")  # a changed source: seen once the kept answer is stale
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 0.0)
    assert client.get(window_url(client, pid, sid)).status_code == 409
    assert len(stat_keys) == 2
    assert client.get(window_url(client, pid, sid)).status_code == 409
    assert len(stat_keys) == 3  # a TTL of 0 keeps nothing


def test_range_requests_within_the_ttl_stat_the_source_once(
    client: TestClient, tmp_path: Path, stat_keys: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, sid, source = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)
    stat_keys.clear()
    for i in range(20):
        res = client.get(media_url(client, pid, sid), headers={"Range": f"bytes={i}-{i + 9}"})
        assert (res.status_code, res.content) == (206, DATA[i : i + 10])
    assert [Path(x) for x in stat_keys] == [source]


def test_a_source_removed_after_its_key_was_kept_is_404_not_500(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, sid, source = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)
    url = media_url(client, pid, sid)
    assert client.get(url).status_code == 200  # key kept
    source.unlink()
    res = client.get(url)
    assert (res.status_code, res.json()["detail"]) == (404, "source is failed")


def test_a_probe_not_kept_is_a_409_the_page_asks_again_and_a_failed_probe_a_404(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe that read the timeline copy otherwise than its key names is not kept: the source
    and window routes answer 409 (not 404 "failed"), the next request answers as usual. A probe
    that failed for a real reason is still a 404."""
    pid, sid, _ = make_project(client, tmp_path)
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 0.0)
    state = {"read": True}  # no copy at the key's name, the probe reads one
    monkeypatch.setattr("cutpoint.ui.media.timeline_read", lambda _i: state["read"])
    url, window = media_url(client, pid, sid), window_url(client, pid, sid)
    res = client.get(url)
    assert (res.status_code, res.json()["detail"]) == (409, "source is preparing")
    res = client.get(window)
    assert (res.status_code, res.json()["detail"]) == (
        409,
        "window is not ready (source is preparing)",
    )
    state["read"] = False
    assert client.get(url).status_code == 200
    res = client.get(window)
    assert (res.status_code, res.json()["detail"]) == (409, "window is not ready (source is ready)")
    (tmp_path / "footage" / "a.mp4").write_bytes(DATA + b"changed")  # probed again, and fails
    patch_ui(monkeypatch, "probe", lambda _path: (_ for _ in ()).throw(FFmpegError("broken")))
    res = client.get(url)
    assert (res.status_code, res.json()["detail"]) == (404, "source is failed")


@pytest.mark.parametrize(
    ("named", "vanishes"),
    [(True, True), (False, False), (False, True)],
    ids=["vanishes-after-probe", "made-up-key", "made-up-key-missing-file"],
)
def test_a_probe_is_kept_when_its_key_cannot_be_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: bool, vanishes: bool
) -> None:
    """The check that a probe read the copy state its key names stats the source again: a source
    gone by then (or a key not named from it) keeps its probe result as before that check,
    instead of a stat error turning a probe that succeeded into "failed"."""
    src = tmp_path / "a.mkv"
    src.write_bytes(DATA)
    media = ui.Media()
    key = media.key(src) if named else "k"
    assert key is not None

    def probe(path: Path):
        if vanishes:
            src.unlink()
        return media_info(Path(path), duration=10.0)

    patch_ui(monkeypatch, "probe", probe)
    res = media.info(src, key)
    assert res is not None and res[:3] == (False, 10.0, 1)
    assert media.probed[key] == res and media._proxy_key(key) == key


def test_window_content_keys_are_per_project(
    client: TestClient, tmp_path: Path, stat_keys: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, sid, source = make_project(client, tmp_path)
    other_folder = tmp_path / "other-footage"
    other_folder.mkdir()
    other_source = other_folder / "a.mp4"
    other_source.write_bytes(b"another file")
    res = client.post("/api/projects", json={"name": "Other", "source": str(other_folder)})
    assert res.status_code == 200, res.text
    other = res.json()["id"]
    other_sid = client.get(f"/api/projects/{other}").json()["sources"][0]["id"]
    patch_ui(monkeypatch, "MEDIA_LOOKUP_S", 3600.0)
    stat_keys.clear()
    for _ in range(3):
        for p, s in ((pid, sid), (other, other_sid)):
            assert client.get(window_url(client, p, s)).status_code == 409
    assert sorted(Path(x) for x in stat_keys) == sorted([source, other_source])  # once each
    lookups: ui.MediaLookups = client.app.state.lookups
    seen = {pid_: v[3] for (_, pid_), v in lookups.kept.items()}
    assert seen[pid] == {str(source): ui.Media.key(source)}
    assert seen[other] == {str(other_source): ui.Media.key(other_source)}


def test_the_project_stats_each_source_once_with_windows_and_failures(
    client: TestClient, tmp_path: Path, stat_keys: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1085 A745: the status, windows, failed windows and duration of a source share one key."""
    folder = tmp_path / "footage"
    folder.mkdir()
    sources = [folder / "a.mkv", folder / "b.mkv"]  # need a proxy: windows play
    for i, f in enumerate(sources):
        f.write_bytes(DATA + bytes([i]))
    res = client.post("/api/projects", json={"name": "Trip", "source": str(folder)})
    assert res.status_code == 200, res.text
    pid = res.json()["id"]
    media: ui.Media = client.app.state.media
    p = ui.project_dir(pid)
    for f in sources:
        key = ui.Media.key(f)
        media.info(f, key)
        pkey = media._proxy_key(key)
        media.windows[(p, pkey)] = {(0, 100): p / "ui" / "proxy" / f"{pkey}.w0-100.mp4"}
        media.window_failures[(p, pkey)] = {(200, 300): "boom"}
    stat_keys.clear()
    listed = client.get(f"/api/projects/{pid}").json()["sources"]
    assert sorted(Path(x) for x in stat_keys) == sorted(sources)  # once each
    assert [(s["status"], s["proxy"], s["duration"]) for s in listed] == [
        ("needs-proxy", True, 10.0)
    ] * 2
    assert [[w["lo"] for w in s["windows"]] for s in listed] == [[0.0]] * 2
    assert [s["failed"] for s in listed] == [[{"lo": 2.0, "hi": 3.0, "reason": "boom"}]] * 2
    # an unreadable source (its stat fails): checked once, listed as failed without windows
    counted, unreadable = ui.Media.key, []

    def key(f: Path) -> str | None:
        if f.name != "b.mkv":
            return counted(f)
        unreadable.append(f)
        return None

    monkeypatch.setattr(ui.Media, "key", staticmethod(key))
    stat_keys.clear()
    listed = client.get(f"/api/projects/{pid}").json()["sources"]
    assert [Path(x) for x in stat_keys] == [sources[0]] and unreadable == [sources[1]]
    gone = next(s for s in listed if s["name"] == "b.mkv")
    assert (gone["status"], gone["proxy"], gone["progress"]) == ("failed", False, None)
    assert (gone["windows"], gone["pending"], gone["failed"]) == ([], [], [])


# ---------------------------------------------------------------- slow-start hints


@pytest.mark.parametrize(
    ("data", "expect"),
    [
        (box(b"ftyp", b"isom") + box(b"moov", box(b"mvex")) + box(b"moof") + box(b"mdat"), True),
        (box(b"ftyp") + box(b"moov") + box(b"sidx") + box(b"moof") + box(b"mdat"), False),
        (box(b"ftyp") + box(b"moov") + box(b"mdat", b"x" * 100), False),  # flat, faststart
        (box(b"ftyp") + box(b"mdat", b"x" * 100) + box(b"moov"), False),  # flat, moov at the end
        (
            box(b"ftyp")
            + struct.pack(">I", 1)
            + b"free"
            + struct.pack(">Q", 24)
            + b"x" * 8
            + box(b"moof"),
            True,
        ),  # a 64-bit box size
        (box(b"ftyp") + struct.pack(">I", 0) + b"mdat" + b"x" * 20, False),  # to the end
        (struct.pack(">I", 3) + b"ftyp" + box(b"moof"), False),  # a broken size
        (b"\x1a\x45\xdf\xa3 webm", False),
        (b"", False),
    ],
)
def test_fragmented_mp4(tmp_path: Path, data: bytes, expect: bool) -> None:
    f = tmp_path / "v.mp4"
    f.write_bytes(data)
    assert ui.fragmented_mp4(f) is expect


def test_fragmented_mp4_of_a_missing_file_is_false(tmp_path: Path) -> None:
    assert ui.fragmented_mp4(tmp_path / "gone.mp4") is False


def no_drive_type(root: str) -> int:
    raise OSError("no drive type")  # Windows then falls back to stage.is_remote


def test_the_project_lists_its_slow_start_hints(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_ui(monkeypatch, "_REMOTE", {})
    monkeypatch.setattr(winvol, "drive_type", no_drive_type)  # tested apart
    monkeypatch.setattr(stage, "is_remote", lambda path: True)
    fragmented = box(b"ftyp") + box(b"moov", box(b"mvex")) + box(b"moof") + box(b"mdat")
    pid, sid, _ = make_project(client, tmp_path, fragmented)
    project = client.get(f"/api/projects/{pid}").json()
    assert project["network"] is True
    assert project["sources"][0]["fragmented"] is None  # not probed yet: the listing never reads
    assert client.get(media_url(client, pid, sid)).status_code == 200  # probes it
    assert client.get(f"/api/projects/{pid}").json()["sources"][0]["fragmented"] is True


def test_a_flat_source_on_local_storage_has_no_hints(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_ui(monkeypatch, "_REMOTE", {})
    monkeypatch.setattr(winvol, "drive_type", no_drive_type)  # tested apart
    monkeypatch.setattr(stage, "is_remote", lambda path: False)
    pid, sid, _ = make_project(client, tmp_path, box(b"ftyp") + box(b"moov") + box(b"mdat"))
    assert client.get(media_url(client, pid, sid)).status_code == 200
    project = client.get(f"/api/projects/{pid}").json()
    assert (project["network"], project["sources"][0]["fragmented"]) == (False, False)


def test_a_check_that_raced_an_in_app_delete_is_not_kept(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A media request that passed the folder check while the delete finished keeps nothing, so
    the next one is 404 rather than a kept 200."""
    pid, sid, _ = make_project(client, tmp_path)
    url = media_url(client, pid, sid)
    lookups: ui.MediaLookups = client.app.state.lookups
    real_dir = ui.project_dir

    def racing(pid: str) -> Path:
        p = real_dir(pid)
        lookups.forget(p)  # the delete ends between the check and the store
        return p

    patch_ui(monkeypatch, "project_dir", racing)
    assert client.get(url).status_code == 200  # served from the check it made
    assert lookups.kept == {}
    patch_ui(monkeypatch, "project_dir", real_dir)
    shutil.rmtree(ui.projects_dir() / pid)
    assert client.get(url).status_code == 404


@pytest.mark.parametrize(
    ("kind", "expect"), [(3, False), (2, True), (4, True), (6, False), (0, False)]
)
def test_on_windows_the_drive_type_says_network(
    monkeypatch: pytest.MonkeyPatch, kind: int, expect: bool
) -> None:
    """Fixed (3) or RAM (6) drives are local, also F: and beyond; removable (2) and remote (4,
    also a UNC path) are named; an unknown type (0) is not."""
    patch_ui(monkeypatch, "_REMOTE", {})
    monkeypatch.setattr(sys, "platform", "win32")
    roots: list[str] = []
    monkeypatch.setattr(winvol, "drive_type", lambda root: roots.append(root) or kind)
    monkeypatch.setattr(stage, "is_remote", lambda path: pytest.fail("not asked on Windows"))
    p = Path("F:/Projects/trip")
    assert ui.on_network(p) is expect
    assert roots == [p.anchor]


def test_on_windows_a_failed_drive_type_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_ui(monkeypatch, "_REMOTE", {})
    monkeypatch.setattr(sys, "platform", "win32")

    def broken(root: str) -> int:
        raise OSError("no kernel32")

    monkeypatch.setattr(winvol, "drive_type", broken)
    monkeypatch.setattr(stage, "is_remote", lambda path: True)
    assert ui.on_network(Path("F:/Projects/trip")) is True
