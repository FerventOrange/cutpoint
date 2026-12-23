"""``scripts/label_review.py``, the blind review page: answers saved as a label file the bench
reads and resumed from it, a file that is not this review never overwritten, the page and its
state carrying no origin, write requests only from the page, byte ranges, and the ffmpeg clips
(the source untouched, the temporary folder removed). Pools and footage are synthetic."""

from __future__ import annotations

import hashlib
import http.client
import json
import subprocess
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
def test_an_answer_goes_to_the_moment_its_token_names(served, tmp_path: Path) -> None:
    """The answer is saved for the token in the request, not for the moment shown."""
    r, port = served
    assert r.view()["position"] == 1
    origin = f"http://127.0.0.1:{port}"
    body = {"token": 2, "answer": "skip"}
    assert request(port, "POST", "/api/answer", body, Origin=origin)[0] == 200
    assert r.answers == {r.order[2]: "skip"}
    data = json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))
    assert data["skip"] == [list(r.moments[r.order[2]])] and data["keep"] == []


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
         "-c:a", "aac", "-shortest", str(src)],
        check=True,
    )  # fmt: skip
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    clips = lr.Clips(src, 20.0, 1.0, lr.ffmpeg_cutter(ffmpeg_utils.probe(src)))
    try:
        clip = clips.get("m001", (5.0, 9.0))
        assert abs(ffmpeg_utils.probe(clip).duration - 6.0) < 0.5
    finally:
        clips.close()
    assert not clips.folder.exists()
    assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
