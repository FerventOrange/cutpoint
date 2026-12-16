"""The missing-models banner's routes (#1718): what is listed, and that a download needs a
component the install is missing and starts only through the one job."""

from __future__ import annotations

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from cutpoint import capabilities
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
OLLAMA = {
    **WHISPER,
    "component": "ollama",
    "name": "qwen3.5:9b",
    "command": "ollama pull qwen3.5:9b",
}


def test_missing_models_lists_what_capabilities_reports(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(capabilities, "missing_models", lambda edition: [WHISPER, OLLAMA])
    got = client.get("/api/models/missing").json()["models"]
    assert [(m["component"], m["downloadable"]) for m in got] == [
        ("whisper", True),
        ("ollama", False),
    ]
    assert "path" not in got[0] and got[0]["size_bytes"] == 484_000_000

    monkeypatch.setattr(capabilities, "missing_models", lambda edition: [])
    assert client.get("/api/models/missing").json() == {"models": []}


def test_a_failing_check_reads_as_nothing_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(edition: str) -> list[dict]:
        raise RuntimeError("broken")

    monkeypatch.setattr(capabilities, "missing_models", boom)
    assert client.get("/api/models/missing").json() == {"models": []}


def test_download_runs_setup_for_the_missing_components_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(capabilities, "missing_models", lambda edition: [WHISPER, OLLAMA])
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
