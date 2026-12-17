"""A clips folder whose files Cutpoint cannot prove are its own (manifest.json without stamps,
edited, or a clip changed since) stops ``clips --force``, ``extend`` in place and
``edit --force`` before any encoding or analysis, as the swap would after (step 3)."""

from __future__ import annotations

import json
import logging

from cutpoint import cache, cli, folders
from test_clip_resume import _clips, _Encoder, _project, cpu_encoder
from test_edit import pipeline

__all__ = ["cpu_encoder", "pipeline"]  # fixtures

NOT_OURS = "Cutpoint cannot tell that they are its own"


def _unstamped(folder) -> None:
    """manifest.json as an older version wrote it."""
    data = json.loads((folder / "manifest.json").read_bytes())
    data.pop("stamp")
    for e in data["clips"]:
        e.pop("stamp", None)
    cache.save_json(folder / "manifest.json", data)


def test_clips_force_stops_before_encoding(home, monkeypatch, caplog):
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    out = project / "clips"
    again = _Encoder(monkeypatch)
    assert _clips(project, "--force") == 0  # stamped: Cutpoint's, replaced
    assert again.encoded
    (out / "002_b.mp4").write_bytes(b"trimmed by the user")  # a changed clip
    third = _Encoder(monkeypatch)
    with caplog.at_level(logging.ERROR):
        assert _clips(project, "--force") == 1
    assert third.encoded == []
    assert "Cannot replace 002_b.mp4" in caplog.text and "it is yours" in caplog.text
    (out / "002_b.mp4").unlink()
    _unstamped(out)
    with caplog.at_level(logging.ERROR):
        assert _clips(project, "--force") == 1
    assert third.encoded == []
    assert NOT_OURS in caplog.text


def test_extend_in_place_stops_before_encoding(home, monkeypatch, caplog):
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    out = project / "clips"
    argv = ["extend", str(out), "--seconds", "1", "--no-speech-aware", "--out", str(out), "--force"]
    again = _Encoder(monkeypatch)
    assert cli.main(argv) == 0  # stamped: Cutpoint's, replaced
    assert again.encoded
    edited = json.loads((out / "manifest.json").read_bytes()) | {"note": "mine"}
    (out / "manifest.json").write_text(json.dumps(edited), encoding="utf-8")
    third = _Encoder(monkeypatch)
    with caplog.at_level(logging.ERROR):
        assert cli.main(argv) == 1
    assert third.encoded == []
    assert NOT_OURS in caplog.text and "Rename the folder" in caplog.text
    assert json.loads((out / "manifest.json").read_bytes())["note"] == "mine"


def test_edit_force_stops_before_analyzing(pipeline, home, caplog):
    video, calls = pipeline.video, pipeline.calls
    clips_dir = home / "projects" / "My Clip" / "clips"
    clips_dir.mkdir(parents=True)
    (clips_dir / "001_old.mp4").write_bytes(b"old")
    (clips_dir / "manifest.json").write_text(json.dumps({"clips": [{"file": "001_old.mp4"}]}))
    assert cli.main(["edit", str(video), "--force"]) == 1
    assert calls == []
    assert NOT_OURS in caplog.text
    folders.save_manifest(clips_dir, {"clips": [{"file": "001_old.mp4"}]})  # Cutpoint's
    assert cli.main(["edit", str(video), "--force"]) == 0
    assert calls
