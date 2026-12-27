"""``scripts/label_review.py``, the blind review page: answers saved as a label file the bench
reads and resumed from it, a file that is not this review never overwritten, the page and its
state carrying no origin, answers only for moments the page was given, write requests only from
the page, byte ranges, the ffmpeg clips (the source untouched, the temporary folder removed),
the pre-cut, a running cut stopped on close, and old folders swept. Pools and footage are
synthetic."""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from conftest import load_script, needs_ffmpeg

pytestmark = pytest.mark.script
lr = load_script("label_review")
bench = load_script("bench")

POOL = {
    "kind": "cutpoint-label-pool",
    "schema": 1,
    "video": "clip-a.mp4",
    "duration": 600.0,
    "seed": 1,
    "top": 2,
    "random_share": 0.25,
    "projects": ["runs/secret-variant/clip-a"],
    "moments": [
        {"id": "m001", "start": 10.0, "end": 18.0, "from": [{"project": "p", "rank": 1}]},
        {"id": "m002", "start": 100.0, "end": 108.0, "from": [{"random": True}]},
        {"id": "m003", "start": 200.0, "end": 212.0, "from": [{"project": "p", "rank": 2}]},
        {"id": "m004", "start": 300.0, "end": 306.0, "from": [{"project": "p", "rank": 3}]},
    ],
}


def review(tmp_path: Path, seed: int = 5, sha: str = "a" * 64, by: str = "owner") -> object:
    return lr.Review(POOL, sha, tmp_path / "labels.json", seed, by)


def current(r) -> str:
    """The pool id of the moment the page shows."""
    return r.moment_id(r.view()["moment"]["token"])


def answer_current(r, answer: str) -> str:
    mid = current(r)
    r.answer(mid, answer)
    return mid


def test_answers_are_saved_as_labels_and_resumed(tmp_path: Path) -> None:
    """Every answer rewrites the label file: keep and skip ranges the bench loads, unsure in
    neither list. A new sitting keeps the answers and starts at the first unanswered moment."""
    r = review(tmp_path)
    first = answer_current(r, "keep")
    second = answer_current(r, "unsure")
    data = json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))
    spans = {m["id"]: [m["start"], m["end"]] for m in POOL["moments"]}
    assert data["keep"] == [spans[first]] and data["skip"] == []
    assert data["unsure"] == [spans[second]]
    assert data["labelled_by"] == "owner"
    labels, _ = bench.load_label_file(tmp_path / "labels.json")
    assert labels["keep"] == [tuple(spans[first])]

    again = review(tmp_path)
    assert again.answers == {first: "keep", second: "unsure"}
    third = current(again)
    assert third == current(r) and third not in (first, second)
    again.answer(third, "skip")
    again.back()
    again.back()
    assert current(again) == second and again.view()["moment"]["answer"] == "unsure"
    again.answer(second, "keep")  # changed after going back
    data = json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))
    assert data["keep"] == sorted([spans[first], spans[second]]) and data["unsure"] == []
    assert data["skip"] == [spans[third]]


@pytest.mark.parametrize(
    ("existing", "seed", "sha", "by"),
    [
        ({"video": "clip-a.mp4", "keep": [[1, 2]]}, 5, "a" * 64, "owner"),  # hand-made
        (None, 5, "b" * 64, "owner"),  # the review of another pool file
        (None, 6, "a" * 64, "owner"),  # another order seed
        (None, 5, "a" * 64, "someone else"),  # another labeller
    ],
)
def test_a_file_that_is_not_this_review_is_refused(tmp_path: Path, existing, seed, sha, by) -> None:
    out = tmp_path / "labels.json"
    if existing is None:
        answer_current(review(tmp_path), "keep")
    else:
        out.write_text(json.dumps(existing), encoding="utf-8")
    before = out.read_bytes()
    with pytest.raises(ValueError):
        review(tmp_path, seed=seed, sha=sha, by=by)
    assert out.read_bytes() == before


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[object, int]]:
    """The review server on a free loopback port, with a fake cutter (no ffmpeg)."""

    def cut(video: Path, lo: float, hi: float, out: Path) -> None:
        out.write_bytes(bytes(range(256)) * 4)

    r = review(tmp_path)
    clips = lr.Clips(tmp_path / "clip-a.mp4", r.duration, 2.0, cut)
    server = lr.make_server(r, clips)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield r, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        clips.close()


def request(port: int, method: str, path: str, body=None, **headers) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    data = None if body is None else json.dumps(body).encode("utf-8")
    if data is not None:
        headers.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    out = resp.status, resp.read()
    conn.close()
    return out


@pytest.mark.network
def test_the_page_is_blind(served) -> None:
    """Neither the page nor its state names a moment's origin, rank, score, source time or pool
    id (numbered in time order, F2 of review round 1); the moment is its position."""
    r, port = served
    _, page = request(port, "GET", "/")
    status, raw = request(port, "GET", "/api/state")
    assert status == 200
    state = json.loads(raw)
    assert set(state["moment"]) == {"token", "answer", "clip", "lead", "length"}
    assert state["moment"]["token"] == state["position"] - 1
    words = ("secret-variant", "rank", "random", "score", "project", '"from"', "start")
    for text in (page.decode("utf-8"), raw.decode("utf-8")):
        for word in (*words, *(m["id"] for m in POOL["moments"])):
            assert word not in text
    moment = r.moments[current(r)]
    assert state["moment"]["length"] == moment[1] - moment[0]
    assert request(port, "GET", state["moment"]["clip"])[0] == 200


@pytest.mark.network
def test_writes_only_from_the_page(served, tmp_path: Path) -> None:
    """An answer from the page is saved; one from another site, another host name or not as
    JSON is refused and writes nothing."""
    r, port = served
    good = {"token": r.view()["moment"]["token"], "answer": "skip"}
    assert request(port, "POST", "/api/answer", good, Origin="http://evil.example")[0] == 403
    assert request(port, "POST", "/api/answer", good, Host="evil.example")[0] == 403
    assert request(port, "POST", "/api/answer", good, **{"Content-Type": "text/plain"})[0] == 415
    assert not (tmp_path / "labels.json").exists()
    origin = f"http://127.0.0.1:{port}"
    status, raw = request(port, "POST", "/api/answer", good, Origin=origin)
    assert status == 200 and json.loads(raw)["answered"] == 1
    assert json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))["skip"]


@pytest.mark.network
def test_an_answer_goes_to_a_moment_the_page_was_given(served, tmp_path: Path) -> None:
    """The answer is saved for the token in the request, not for the moment shown, but only
    for a moment the page has been given: the pilot's server took one for any token and then
    skipped the moments in between. Back and a changed answer still work."""
    r, port = served

    def post(path: str, body: dict) -> tuple[int, dict]:
        status, raw = request(port, "POST", path, body, Origin=f"http://127.0.0.1:{port}")
        return status, json.loads(raw)

    assert json.loads(request(port, "GET", "/api/state")[1])["moment"]["token"] == 0
    assert post("/api/answer", {"token": 0, "answer": "keep"})[1]["position"] == 2
    labels = tmp_path / "labels.json"
    before = labels.read_bytes()
    status, body = post("/api/answer", {"token": 3, "answer": "skip"})  # never shown
    assert status == 409 and "not been shown" in body["error"]
    assert r.answers == {r.order[0]: "keep"} and r.view()["position"] == 2
    assert labels.read_bytes() == before
    assert post("/api/answer", {"token": 1, "answer": "skip"})[0] == 200
    post("/api/back", {})
    assert post("/api/back", {})[1]["moment"]["token"] == 0
    assert post("/api/answer", {"token": 1, "answer": "unsure"})[0] == 200  # not the one shown
    assert r.answers == {r.order[0]: "keep", r.order[1]: "unsure"}
    data = json.loads(labels.read_text(encoding="utf-8"))
    assert data["unsure"] == [list(r.moments[r.order[1]])] and data["skip"] == []


@pytest.mark.network
def test_clips_are_served_in_byte_ranges(served) -> None:
    r, port = served
    path = f"/clip/{r.view()['moment']['token']}.mp4"
    status, whole = request(port, "GET", path)
    assert status == 200 and len(whole) == 1024
    assert request(port, "GET", path, Range="bytes=10-19") == (206, whole[10:20])
    assert request(port, "GET", path, Range="bytes=-4") == (206, whole[-4:])
    assert request(port, "GET", path, Range="bytes=5000-")[0] == 416


def test_close_does_not_wait_for_a_hung_or_dropped_cut(tmp_path: Path, monkeypatch) -> None:
    """F4 of review round 1: a cut that never ends must not hold close() forever, and cuts
    still queued are dropped without waiting for them (a cancelled future never counts as
    done for ``concurrent.futures.wait``, which kept close() for its whole limit)."""
    started, release = threading.Event(), threading.Event()

    def cut(*_) -> None:
        started.set()
        release.wait(30)

    clips = lr.Clips(tmp_path / "clip-a.mp4", 600.0, 0.0, cut)
    clips.prefetch([(str(i), (i + 1.0, i + 2.0)) for i in range(3)])
    assert started.wait(10)
    release.set()  # the running cut ends; the two queued ones are dropped
    t0 = time.monotonic()
    clips.close()
    assert time.monotonic() - t0 < lr.CLOSE_WAIT_S / 2
    assert not clips.folder.exists()

    monkeypatch.setattr(lr, "CLOSE_WAIT_S", 0.2)
    started2, hung = threading.Event(), threading.Event()

    def hang(*_) -> None:
        started2.set()
        hung.wait(30)

    clips = lr.Clips(tmp_path / "clip-a.mp4", 600.0, 0.0, hang)
    clips.prefetch([("0", (1.0, 2.0))])
    try:
        assert started2.wait(10)
        t0 = time.monotonic()
        clips.close()
        assert time.monotonic() - t0 < 10  # the cut hangs for 30 s
        assert not hung.is_set() and not clips.folder.exists()
    finally:
        hung.set()


@needs_ffmpeg
def test_ffmpeg_clips_leave_the_source_and_no_temp_files(tmp_path: Path) -> None:
    """A clip covers the moment and its padding; the source is unchanged and the temporary
    folder is gone after close."""
    from cutpoint import ffmpeg_utils  # noqa: PLC0415

    src = tmp_path / "clip-a.mp4"
    subprocess.run(
        [ffmpeg_utils.find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         "testsrc=size=160x120:rate=10:duration=20", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=20", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest",
         "-metadata", "location=+10.0000+020.0000/", "-metadata", "title=x",
         "-timecode", "01:02:03:04", str(src)],
        check=True,
    )  # fmt: skip
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    clips = lr.Clips(src, 20.0, 1.0, lr.ffmpeg_cutter(ffmpeg_utils.probe(src)))
    try:
        clip = clips.get("m001", (5.0, 9.0))
        assert abs(ffmpeg_utils.probe(clip).duration - 6.0) < 0.5
        tags = subprocess.run(
            [ffmpeg_utils.find_tool("ffprobe"), "-v", "error", "-show_entries",
             "format_tags:stream_tags:stream=codec_type", "-of", "json", str(clip)],
            check=True, capture_output=True, text=True,
        ).stdout.lower()  # fmt: skip
        assert not any(tag in tags for tag in ("location", "title", "timecode"))
        assert '"codec_type": "data"' not in tags
    finally:
        clips.close()
    assert not clips.folder.exists()
    assert hashlib.sha256(src.read_bytes()).hexdigest() == digest


def test_the_cut_argv_drops_global_tags_and_chapters(monkeypatch) -> None:
    """The clips carry no camera tags: the argv asks for no global metadata and no chapters,
    before the output file, and maps one video and the audio only."""
    import cutpoint.encode  # noqa: PLC0415

    monkeypatch.setattr(cutpoint.encode, "preview_filter", lambda _: "")
    info = type("I", (), {"audio_streams": 1, "duration": 60.0})
    argv = lr.ffmpeg_cutter(info).argv(Path("a.mp4"), 1.0, 5.0, Path("out.mp4"))
    assert argv[-1] == "out.mp4"
    assert argv[argv.index("-map_metadata") + 1] == "-1"
    assert argv[argv.index("-map_chapters") + 1] == "-1"
    assert argv.index("-map_chapters") < len(argv) - 1
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "-map"] == ["0:V:0", "0:a:0?"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("code", "when", "stopping"),
    [
        (255, "before", True),  # the flag is already set
        (255, "later", True),  # the flag is set after the exit was read, while it waits for it
        (255, "never", False),  # a real failure
        (1, "later", False),  # not Ctrl+Break's exit: no waiting, so a late stop changes nothing
    ],
)
def test_a_cut_ended_while_stopping_is_a_stop_not_a_failure(
    monkeypatch, code: int, when: str, stopping: bool
) -> None:
    """Ctrl+Break reaches ffmpeg too (exit 255), maybe before the stop flag is set: with a stop
    requested that is "stopping"; without one (or with another exit code) "ffmpeg failed"."""

    class Flag(threading.Event):
        """The stop flag. "later" sets it inside the wait for it, which the cutter starts only
        after it has read the exit code: the order does not depend on how fast a child runs."""

        waited = False

        def wait(self, timeout: float | None = None) -> bool:
            self.waited = True
            if when == "later":
                self.set()
            return super().wait(timeout)

    flag = Flag()
    monkeypatch.setattr(lr, "_STOPPING", flag)
    monkeypatch.setattr(lr, "STOP_FLAG_WAIT_S", 0.5)
    if when == "before":
        flag.set()
    cutter = lr.ChildCutter(
        lambda *_: [sys.executable, "-c", f"import sys; sys.stderr.write('x'); sys.exit({code})"]
    )
    with pytest.raises(lr.CutError) as err:
        cutter(Path("a.mp4"), 1.0, 2.0, Path("out.mp4"))
    assert ("stopping" in str(err.value)) is stopping
    assert (f"ffmpeg failed (exit {code})" in str(err.value)) is not stopping
    if code != 255:
        assert not flag.waited  # no wait for the flag: the late stop never got its chance


def test_an_interrupt_sets_the_stop_flag_once(monkeypatch) -> None:
    """The first signal marks the session as stopping and raises; later ones do nothing."""
    flag = threading.Event()
    monkeypatch.setattr(lr, "_STOPPING", flag)
    with pytest.raises(KeyboardInterrupt):
        lr._interrupt(signal.SIGINT, None)
    assert flag.is_set()
    assert lr._interrupt(signal.SIGINT, None) is None


@pytest.mark.slow
def test_close_stops_a_running_cut_and_removes_the_folder(tmp_path: Path) -> None:
    """The pilot (#1392, Windows): a stopped server left its clip folder and a running ffmpeg
    behind, and a SIGTERM waited for the running cut. close() stops the child (a stand-in
    for a long ffmpeg) and removes the folder without waiting for the cut."""
    cutter = lr.ChildCutter(lambda *_: [sys.executable, "-c", "import time; time.sleep(600)"])
    clips = lr.Clips(tmp_path / "clip-a.mp4", 600.0, 0.0, cutter, root=tmp_path)
    clips.prefetch([("0", (1.0, 2.0))])
    deadline = time.monotonic() + 60
    while not cutter.running and time.monotonic() < deadline:
        job = clips.jobs.get("0")
        if job is not None and job.done():
            clips.close()
            pytest.fail(f"the cut ended early: {job.exception()!r}")
        time.sleep(0.05)
    (proc,) = list(cutter.running)
    try:
        clips.close()
        assert proc.poll() is not None  # stopped and waited for, not left running
        assert not clips.folder.exists()
        with pytest.raises(lr.CutError):  # no new child after the stop
            cutter(tmp_path / "clip-a.mp4", 1.0, 2.0, tmp_path / "x.mp4")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(30)


@pytest.mark.slow
def test_folders_of_a_killed_session_are_swept(tmp_path: Path) -> None:
    """A folder of this script whose owner process is gone is removed at the start; one whose
    owner runs is kept however old it is (a session left open for days keeps its clips). One
    without an owner file (the earlier version, a crash before it was written) is removed only
    once it is older than a day, and anything not named as this script's folders never."""
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(60)

    def folder(name: str, pid: int | None) -> Path:
        path = tmp_path / name
        path.mkdir()
        if pid is not None:
            owner = {"pid": pid, "started": time.time()}
            (path / lr.OWNER).write_text(json.dumps(owner), encoding="utf-8")
        (path / "0.mp4").write_bytes(b"clip")
        return path

    dead = folder(f"{lr.PREFIX}dead", gone.pid)
    live = folder(f"{lr.PREFIX}live", os.getpid())
    no_owner = folder(f"{lr.PREFIX}no-owner", None)
    foreign = folder("someone-else", None)
    assert lr.sweep_stale(tmp_path, now=time.time()) == [dead]  # no_owner is fresh
    assert not dead.exists() and all(p.exists() for p in (live, no_owner, foreign))
    later = time.time() + 2 * lr.STALE_S  # every folder is now older than a day
    assert lr.sweep_stale(tmp_path, now=later) == [no_owner]
    assert not no_owner.exists() and live.exists() and foreign.exists()


@pytest.mark.network
def test_precut_cuts_every_clip_before_the_address(tmp_path: Path, monkeypatch, caplog) -> None:
    """--precut: every clip exists before the page's address is printed, the progress lines
    name no pool id, token or source time, and the folder is gone at the end."""
    from cutpoint import ffmpeg_utils  # noqa: PLC0415

    pool, video = tmp_path / "pool.json", tmp_path / "clip-a.mp4"
    pool.write_text(json.dumps(POOL), encoding="utf-8")
    video.write_bytes(b"")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(lr.signal, "signal", lambda *_: None)
    monkeypatch.setattr(lr, "_STOPPING", threading.Event())
    monkeypatch.setattr(ffmpeg_utils, "probe", lambda _: type("I", (), {"duration": 600.0}))
    monkeypatch.setattr(lr, "ffmpeg_cutter", lambda _: lambda v, lo, hi, out: out.write_bytes(b"x"))
    seen = {}
    real = lr.make_server

    def make_server(review, clips, **kw):
        seen["clips"] = sorted(p.name for p in clips.folder.glob("*.mp4"))
        seen["address"] = "open http" in caplog.text
        seen["folder"] = clips.folder
        server = real(review, clips, **kw)
        server.serve_forever = lambda: (_ for _ in ()).throw(KeyboardInterrupt)
        return server

    monkeypatch.setattr(lr, "make_server", make_server)
    caplog.set_level(logging.INFO)
    argv = ["--pool", str(pool), "--video", str(video), "--out", str(tmp_path / "labels.json")]
    assert lr.main([*argv, "--seed", "5", "--pad", "2", "--precut"]) == 0
    assert seen["clips"] == [f"{i}.mp4" for i in range(4)] and not seen["address"]
    assert "open http" in caplog.text and not seen["folder"].exists()
    progress = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Cut clip")]
    assert len(progress) == 4
    pattern = re.compile(r"Cut clip [1-4] of 4 \(\d+ s so far, about \d+ s left\)")
    assert all(pattern.fullmatch(line) for line in progress)
