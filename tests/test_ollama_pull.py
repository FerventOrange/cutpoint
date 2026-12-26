"""Pulling the Vision role's Ollama model from cutpoint ui's missing-models banner (#1876): the
row shows only when that Ollama answers without the model and a run would use it; the pull goes
to that Ollama's ``/api/pull`` as a job, with its progress, its errors and its Cancel. A fake
Ollama on 127.0.0.1 stands in for the real one: nothing is pulled anywhere."""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import socket
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from cutpoint import backends, capabilities, progress
from cutpoint.config import update_config
from cutpoint.ui import jobs as ui_jobs
from cutpoint.ui import settings as ui_settings
from test_ui_models import OLLAMA, WHISPER, FakeCheck
from ui_helpers import JobSpy

pytestmark = pytest.mark.usefixtures("no_nvenc", "no_keyring")

MODEL = "qwen3.5:9b"  # vision.default_model() in the isolated test environment
WAIT_S = 120.0  # an upper bound only: every wait below ends on an event or a state


@pytest.fixture(autouse=True)
def checks_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any test client's shutdown stops the checks for good (one server per process): reopen."""
    monkeypatch.setattr(ui_settings, "_checks_closed", False)


@pytest.fixture(autouse=True)
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The command line of each job started (as other users of the machine can read it).

    A job's child runs at low priority, which a busy machine starves for minutes: the pull
    jobs here run at normal priority (nothing else about the start changes)."""
    real = ui_jobs.spawn
    started: list[list[str]] = []

    def spawn(args: list[str], **kw: Any) -> Any:
        started.append(list(args))
        return real(args, **kw, low_priority=False)

    monkeypatch.setattr(ui_jobs, "spawn", spawn)
    return started


PROGRESS_LINES = [
    {"status": "pulling manifest"},
    {"status": "pulling abc", "digest": "sha256:abc", "total": 200, "completed": 50},
    {"status": "pulling abc", "digest": "sha256:abc", "total": 200, "completed": 200},
    {"status": "verifying sha256 digest"},
]
NO_SPACE = "write /models/blobs/sha256-abc-partial: no space left on device"
LOGIN = "cpuser:s3cret"  # the user:password of the Ollama URL in OLLAMA_HOST


def _no_login(text: str) -> bool:
    """Neither the user name nor the password of :data:`LOGIN` is in ``text``."""
    return not any(part in text for part in LOGIN.split(":"))


class FakeOllama:
    """An Ollama on 127.0.0.1 (an ephemeral port), each request in its own thread.

    ``tags``: the models ``/api/tags`` lists. ``pull``: how ``/api/pull`` answers: ``ok``
    (progress, then success), ``401`` / ``403``, ``nospace`` (a progress line, then an error
    line), ``drop`` (a progress line, then the connection closes mid-answer) or ``hold`` (a
    progress line, then more until the client is gone: ``gone`` is set). ``bodies`` and
    ``auth``: what each pull sent. ``first`` is set once a pull's first line is sent."""

    def __init__(self, tags: list[str] | None = None, pull: str = "ok") -> None:
        self.tags = list(tags or [])
        self.pull = pull
        self.lines: list[dict[str, Any]] = PROGRESS_LINES  # an ``ok`` pull's before ``success``
        self.bodies: list[Any] = []
        self.auth: list[str | None] = []
        self.first = threading.Event()
        self.gone = threading.Event()
        self.stop = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: Any) -> None:
                pass

            def finish(self) -> None:
                with contextlib.suppress(OSError):  # the client (or ``drop``) closed it
                    super().finish()

            def _json(self, code: int, body: Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _chunk(self, body: Any) -> None:
                data = json.dumps(body).encode() + b"\n"
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    self._json(200, {"models": [{"name": n} for n in fake.tags]})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.bodies.append(json.loads(raw))
                fake.auth.append(self.headers.get("Authorization"))
                if fake.pull in ("401", "403"):
                    self._json(int(fake.pull), {"error": "unauthorized"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                lines = fake.lines if fake.pull == "ok" else PROGRESS_LINES[1:2]
                for line in lines:
                    self._chunk(line)
                fake.first.set()
                if fake.pull == "hold":
                    try:
                        while not fake.stop.is_set():
                            self._chunk(PROGRESS_LINES[1])
                            fake.stop.wait(0.05)  # the fake's own pace, not a test's timing
                    except OSError:
                        fake.gone.set()
                        return
                if fake.pull == "drop":
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                if fake.pull == "nospace":
                    self._chunk({"error": NO_SPACE})
                else:
                    self._chunk({"status": "success"})
                    fake.tags.append(MODEL)  # as Ollama lists it once pulled
                self.wfile.write(b"0\r\n\r\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        # a client that stops reading after "success" (as it should) is no error to print
        self.server.handle_error = lambda *_: None  # type: ignore[method-assign]
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_ollama(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., FakeOllama]]:
    """Start a :class:`FakeOllama` as the configured one (``OLLAMA_HOST``, ``login``: with a
    ``user:password@``, as a user may set it)."""
    made: list[FakeOllama] = []

    def make(tags: list[str] | None = None, pull: str = "ok", login: str = "") -> FakeOllama:
        fake = FakeOllama(tags, pull)
        made.append(fake)
        monkeypatch.setenv(
            "OLLAMA_HOST", f"http://{login}{'@' if login else ''}127.0.0.1:{fake.port}"
        )
        return fake

    yield make
    for fake in made:
        fake.close()


def _until(cond: Callable[[], bool], stop: threading.Event | None = None) -> bool:
    """Wait for ``cond`` (a state another thread or process changes), up to :data:`WAIT_S`."""
    stop = stop or threading.Event()
    for _ in range(int(WAIT_S / 0.02)):
        if cond():
            return True
        stop.wait(0.02)
    return cond()


def _set_config(values: dict[str, Any]) -> None:
    update_config(lambda _data: (values, ()))


# --------------------------------------------------------------------------- the banner row
@pytest.mark.parametrize(
    ("status", "config", "shown"),
    [
        ("missing", {}, True),  # Ollama answered without it; the detection's vision is on
        ("unreachable", {}, False),  # Ollama did not answer: may not be used at all
        ("missing", {"vision_detect": False}, False),  # rating off too: vision is off
        ("missing", {"vision_detect": False, "vision": True}, True),  # the rating uses it
        ("missing", {"vision_assistant": {"provider": "openai", "model": "gpt-x"}}, False),
    ],
)
def test_the_ollama_row_shows_only_when_that_ollama_answers_without_it_and_vision_uses_it(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    config: dict[str, Any],
    shown: bool,
) -> None:
    _set_config(config)
    FakeCheck(monkeypatch, [WHISPER, {**OLLAMA, "path": "10.0.0.5:11434", "status": status}])
    got = client.get("/api/models/missing").json()["models"]
    ollama = [m for m in got if m["component"] == "ollama"]
    assert [m["component"] for m in got if m["component"] != "ollama"] == ["whisper"]
    if shown:
        assert ollama == [
            {
                **{k: OLLAMA[k] for k in ("component", "name", "size_bytes", "command")},
                "status": "missing",
                "downloadable": False,
                "host": "10.0.0.5:11434",
                "pullable": True,
            }
        ]
    else:
        assert ollama == []


def test_capabilities_keeps_the_unreachable_ollama_and_its_command_for_the_cli(
    fake_ollama: Callable[..., FakeOllama],
) -> None:
    """CLI and agents: ``capabilities`` still lists an Ollama that does not answer, with the
    ``ollama pull`` command; only the banner leaves it out."""
    fake = fake_ollama()
    fake.close()  # nothing answers on that port now
    entry = capabilities._ollama_model()
    assert entry is not None
    assert (entry["status"], entry["command"]) == ("unreachable", f"ollama pull {MODEL}")


# --------------------------------------------------------------------------- the pull itself
def test_a_pull_sends_the_model_name_with_the_configured_login_and_reports_each_line(
    fake_ollama: Callable[..., FakeOllama],
) -> None:
    fake = fake_ollama(login="me:s3cret")
    seen: list[tuple[str, int | None, int | None]] = []
    backends.ollama_pull(fake.url, MODEL, lambda *a: seen.append(a))
    assert seen == [
        ("pulling manifest", None, None),
        ("pulling abc", 50, 200),
        ("pulling abc", 200, 200),
        ("verifying sha256 digest", None, None),
    ]
    assert fake.bodies == [{"model": MODEL, "stream": True}]  # the name, nothing else
    assert fake.auth == ["Basic " + base64.b64encode(b"me:s3cret").decode()]


@pytest.mark.parametrize(
    ("pull", "login", "says"),
    [
        ("401", "", "needs a login (HTTP 401): give it in OLLAMA_HOST or ollama_url"),
        ("401", LOGIN, "refused its login (HTTP 401)"),
        ("403", LOGIN, "refused its login (HTTP 403)"),
        ("nospace", LOGIN, f"could not download {MODEL}: {NO_SPACE} (the disk of the"),
        ("drop", LOGIN, f"stopped answering during the download of {MODEL}"),
    ],
)
def test_a_failed_pull_says_why_and_never_the_login(
    fake_ollama: Callable[..., FakeOllama],
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    pull: str,
    login: str,
    says: str,
) -> None:
    fake = fake_ollama(pull=pull, login=login)
    with caplog.at_level(logging.DEBUG):  # every logger, urllib3's connection lines too
        assert capabilities.pull_ollama_model(MODEL, fake.url) == 1
    out, err = capfd.readouterr()
    envelope = json.loads(out.strip().splitlines()[-1])
    host = f"127.0.0.1:{fake.port}"
    assert envelope["ok"] is False
    assert envelope["error"]["message"].startswith(f"Ollama at {host} {says}")
    assert _no_login(out + err + caplog.text)
    failed = [ln for ln in err.splitlines() if '"state":"failed"' in ln]
    assert len(failed) == 1  # the job's step ends failed


def _layer(name: str, total: int, done: int) -> dict[str, Any]:
    return {
        "status": f"pulling {name}",
        "digest": f"sha256:{name}",
        "total": total,
        "completed": done,
    }


@pytest.mark.parametrize(
    ("layers", "shown"),
    [
        # weights, then two small layers: these keep the weights' percent, not 0 again
        (
            [_layer("w", 1000, d) for d in (0, 500, 1000)]
            + [_layer("t", 10, d) for d in (0, 10)]
            + [_layer("p", 20, d) for d in (0, 20)],
            [0, 50, 99],
        ),
        # two large layers of one size: the second stays at 99 % (its status says it runs)
        ([_layer(n, 1000, d) for n in ("a", "b") for d in (0, 500, 1000)], [0, 50, 99]),
    ],
)
def test_a_pull_percent_never_goes_back_nor_reaches_100_before_success(
    fake_ollama: Callable[..., FakeOllama],
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    layers: list[dict[str, Any]],
    shown: list[int],
) -> None:
    monkeypatch.setattr(progress, "MIN_INTERVAL_S", 0.0)  # every update, not two a second
    fake = fake_ollama()
    long = "writing manifest <b>" + "x" * 200  # Ollama's text, cut short: never HTML
    fake.lines = [
        {"status": "pulling manifest"},
        *layers,
        {"status": "verifying sha256 digest"},
        {"status": long},
    ]
    assert capabilities.pull_ollama_model(MODEL, fake.url) == 0
    lines = [
        json.loads(ln.removeprefix("PROGRESS "))
        for ln in capfd.readouterr().err.splitlines()
        if ln.startswith("PROGRESS ")
    ]
    running = [ln for ln in lines if ln["state"] == "running"]
    pcts = [ln["pct"] for ln in running if ln["pct"] is not None]
    assert [p for i, p in enumerate(pcts) if i == 0 or p != pcts[i - 1]] == shown
    assert pcts == sorted(pcts) and max(pcts) < 100
    details = [ln["detail"] for ln in running]
    assert "verifying sha256 digest" in details and long[:80] in details
    assert all(len(d) <= 80 for d in details if d)
    if layers[-1]["digest"] == "sha256:b":
        assert {ln["pct"] for ln in running if ln["detail"] == "pulling b"} == {99}
    assert (lines[-1]["state"], lines[-1]["pct"]) == ("done", 100)
    assert lines[-1]["detail"] == f"{MODEL} is on 127.0.0.1:{fake.port}"


# --------------------------------------------------------------------------- the job
@pytest.mark.parametrize(
    ("tags", "config", "model", "says"),
    [
        ([], {"vision_detect": False}, MODEL, "does not use an Ollama vision model"),
        ([], {}, "other:1b", f"the Vision model is {MODEL} now, not other:1b"),
        ([MODEL], {}, MODEL, f"already has {MODEL}"),
        (None, {}, MODEL, "does not answer"),
        # an Ollama on another machine without the Vision consent: not even its check runs
        (
            [],
            {"vision_assistant": {"provider": "ollama", "url": "http://10.255.0.1:11434"}},
            MODEL,
            "Ollama at 10.255.0.1:11434 is not on this machine: allow vision requests to it in "
            "the Models tab (Vision role, Ollama with this URL) first",
        ),
    ],
)
def test_a_pull_is_refused_when_the_banner_would_not_offer_it(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    fake_ollama: Callable[..., FakeOllama],
    tags: list[str] | None,
    config: dict[str, Any],
    model: str,
    says: str,
) -> None:
    _set_config(config)
    fake = fake_ollama(tags or [])
    if tags is None:
        fake.close()
    spy = JobSpy(monkeypatch)
    res = client.post("/api/models/pull", json={"model": model})
    assert res.status_code == 409 and says in res.json()["detail"]
    assert spy.args == [] and fake.bodies == []


def _job(client: TestClient, job_id: str) -> dict[str, Any]:
    return next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == job_id)


def test_a_pull_job_shows_its_percent_refuses_a_second_and_cancel_stops_its_request(
    client: TestClient,
    fake_ollama: Callable[..., FakeOllama],
    spawned: list[list[str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Also: the configured login stays out of the job's command line (other users of the
    machine can read it), its record and view, every log line and the texts shown."""
    caplog.set_level(logging.DEBUG)
    fake = fake_ollama(pull="hold", login=LOGIN)
    assert capabilities.ollama_pull_url(MODEL) == fake.url  # the URL, without the login
    res = client.post("/api/models/pull", json={"model": MODEL})
    assert res.status_code == 200, res.text
    job = res.json()
    assert job["action"] == "models" and job["project_id"] == ""
    assert fake.first.wait(WAIT_S), "the job's request reached the Ollama"

    def at_25() -> bool:
        steps = _job(client, job["id"])["progress"]["steps"]
        return any(s["step"] == "pull" and s["pct"] == 25 for s in steps)

    assert _until(at_25), "the job shows the stream's completed/total"
    second = client.post("/api/models/pull", json={"model": MODEL})
    # the route's own refusal, not the jobs' "another job is already running"
    assert second.status_code == 409
    assert "a model download is already running" in second.json()["detail"]
    assert len(fake.bodies) == 1, "one pull, not two"

    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 200
    assert fake.gone.wait(WAIT_S), "Cancel closed the request to Ollama"
    assert _until(lambda: _job(client, job["id"])["status"] == "cancelled")
    view = _job(client, job["id"])
    record = client.app.state.jobs.get(job["id"])  # type: ignore[attr-defined]
    kept = {k: v for k, v in vars(record).items() if k not in ("proc", "done")}
    assert len(spawned) == 1 and fake.url in spawned[0]
    assert _no_login(json.dumps(spawned)), "the login is not on the job's command line"
    assert _no_login(json.dumps([view, kept, second.json()], default=str))
    assert _no_login(caplog.text)


@pytest.mark.parametrize(
    ("pull", "status", "error"),
    [("ok", "completed", None), ("nospace", "failed", "no space left on device")],
)
def test_a_pull_job_ends_with_its_outcome_and_the_row_goes_away_after_success(
    client: TestClient,
    fake_ollama: Callable[..., FakeOllama],
    pull: str,
    status: str,
    error: str | None,
) -> None:
    fake = fake_ollama(pull=pull)
    job = client.post("/api/models/pull", json={"model": MODEL}).json()
    assert _until(lambda: _job(client, job["id"])["status"] != "running"), _job(client, job["id"])
    view = _job(client, job["id"])
    assert view["status"] == status
    assert (error is None) == ("error" not in view)
    if error:
        assert view["error"].startswith(f"Ollama at 127.0.0.1:{fake.port} could not download")
        assert error in view["error"]
    # the banner's next check: the Ollama row is there only while the model is not
    assert (capabilities._ollama_model() is None) == (status == "completed")
