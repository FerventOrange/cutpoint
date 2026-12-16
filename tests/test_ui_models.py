"""The missing-models banner's routes (#1718): what is listed, that the check runs in a child
process (it loads torch), and that a download needs a component the install is missing."""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from cutpoint import capabilities
from cutpoint.ui import settings as ui_settings
from ui_helpers import JobSpy

pytestmark = pytest.mark.usefixtures("no_nvenc", "no_keyring")

WHISPER = {
    "component": "whisper",
    "name": "Whisper small",
    "path": "x",
    "size_bytes": 484_000_000,
    "command": "cutpoint setup --only whisper",
    "status": "missing",
}
OLLAMA = {**WHISPER, "component": "ollama", "name": "qwen3.5:9b", "command": "ollama pull x"}


class FakeCheck:
    """Stands in for the child ``python`` of the check: ``spawn`` returns it, ``communicate``
    answers with ``out``. ``started``: the commands it was spawned with."""

    returncode = 0

    def __init__(self, monkeypatch: pytest.MonkeyPatch, found: Any) -> None:
        self.out = found if isinstance(found, str) else json.dumps(found)
        self.started: list[list[str]] = []
        monkeypatch.setattr(ui_settings, "spawn", self.spawn)

        def in_server(*_: Any) -> None:
            raise AssertionError("missing_models ran in the server process")

        monkeypatch.setattr(capabilities, "missing_models", in_server)

    def spawn(self, args: list[str], **_: Any) -> FakeCheck:
        self.started.append(args)
        return self

    def communicate(self, timeout: float | None = None) -> tuple[str, None]:
        return self.out, None


def test_missing_models_lists_what_the_child_reports_not_the_server_process(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: ``capabilities.missing_models`` loads torch and ctranslate2 (10 s, 700 MB): it runs
    in a child process, never in the UI server."""
    check = FakeCheck(monkeypatch, [WHISPER, OLLAMA])
    got = client.get("/api/models/missing").json()["models"]
    assert len(check.started) == 1 and check.started[0][1] == "-c"
    assert [(m["component"], m["downloadable"]) for m in got] == [
        ("whisper", True),
        ("ollama", False),
    ]
    assert "path" not in got[0] and got[0]["size_bytes"] == 484_000_000

    FakeCheck(monkeypatch, [])
    assert client.get("/api/models/missing").json() == {"models": []}


def test_a_failing_check_reads_as_nothing_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCheck(monkeypatch, "not json")
    assert client.get("/api/models/missing").json() == {"models": []}


def test_the_child_check_reads_its_last_line_and_stops_at_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ui_settings, "MISSING_MODELS_CODE", "print('a log line'); print('[]')")
    assert ui_settings.missing_models_check() == []
    monkeypatch.setattr(ui_settings, "MISSING_MODELS_CODE", "import time; time.sleep(60)")
    monkeypatch.setattr(ui_settings, "MISSING_MODELS_S", 1.0)
    with pytest.raises(RuntimeError, match="too long"):
        ui_settings.missing_models_check()


def test_download_runs_setup_for_the_missing_components_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCheck(monkeypatch, [WHISPER, OLLAMA])
    spy = JobSpy(monkeypatch)
    res = client.post("/api/models/download", json={"components": ["whisper"]})
    assert res.status_code == 200
    assert spy.args[0][-3:] == ["setup", "--only", "whisper"] and spy.calls[0]["action"] == "models"

    for body in ({}, {"components": []}, {"components": ["ollama"]}, {"components": ["x;rm"]}):
        assert client.post("/api/models/download", json=body).status_code == 400
    # a lite install does not expect panns: setup would fail there
    res = client.post("/api/models/download", json={"components": ["panns"]})
    assert res.status_code == 409
    assert len(spy.args) == 1

    FakeCheck(monkeypatch, "not json")  # cannot tell what is missing: nothing starts
    assert client.post("/api/models/download", json={"components": ["whisper"]}).status_code == 500
    assert len(spy.args) == 1
