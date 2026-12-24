"""#2079: a clip exported silent with a ``sound_unconfirmed`` warning is marked
``"sound": "unconfirmed"`` in its manifest.json entry (and its ``--json`` row); every other clip
has no ``sound`` key, and readers take a manifest without it, or with another value, as before."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutpoint import assemble, cli, clips, encode, extend, folders, planning
from cutpoint.utils import clip_files
from test_clip_resume import NAMES, _project, _resume_dir
from test_clip_resume import cpu_encoder as cpu_encoder  # probe and the encoder settings faked


class _Encoder:
    """Fake ``export_clip_checked``: each clip of ``quiet`` ends as a real export does whose sound
    could not be confirmed (its ClipSound silent and unconfirmed); each of ``unread`` as one warned sound_unreadable; ``stop_at`` raises Ctrl+C
    before that clip."""

    def __init__(self, monkeypatch, quiet=(), stop_at: str | None = None, unread=()) -> None:
        self.quiet, self.stop_at, self.unread = set(quiet), stop_at, set(unread)
        self.encoded: list[str] = []
        monkeypatch.setattr(clips, "export_clip_checked", self)
        monkeypatch.setattr(extend, "export_clip_checked", self)

    def __call__(self, src, info, start, end, out, *_a, sound=None, **_kw):
        if out.name == self.stop_at:
            raise KeyboardInterrupt
        assert sound is not None  # the caller reads how the export ended
        if out.name in self.quiet:
            sound.silent = sound.unconfirmed = True
        if out.name in self.unread:  # as export_clip_checked ends a clip warned sound_unreadable
            sound.silent, sound.unread = True, True
            sound.unconfirmed = False
        self.encoded.append(out.name)
        out.write_bytes(f"clip {out.name} {start:.2f}".encode())


def _clips(project: Path, *extra: str) -> int:
    return cli.main(["clips", "p", "--segments", str(project / "seg.json"), *extra])


def _sounds(folder: Path) -> dict[str, str | None]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return {e["file"]: e.get("sound") for e in manifest["clips"]}


def _entries(folder: Path) -> list[dict]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return manifest["clips"]


def test_only_the_unconfirmed_clip_gets_the_field(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch, quiet={"002_b.mp4"})
    assert _clips(project) == 0
    entries = {e["file"]: e for e in _entries(project / "clips")}
    assert entries["002_b.mp4"]["sound"] == "unconfirmed"
    assert all("sound" not in e for n, e in entries.items() if n != "002_b.mp4")


def test_a_clip_with_sound_has_no_sound_key(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    assert all("sound" not in e for e in _entries(project / "clips"))


def test_the_field_is_dropped_when_force_exports_the_clip_with_sound(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch, quiet={"001_a.mp4"})
    assert _clips(project) == 0
    assert _sounds(project / "clips")["001_a.mp4"] == "unconfirmed"
    _Encoder(monkeypatch)
    assert _clips(project, "--force") == 0
    assert all("sound" not in e for e in _entries(project / "clips"))


def test_a_resumed_run_writes_the_manifest_of_an_uninterrupted_one(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch, quiet={"001_a.mp4", "003_c.mp4"})
    assert _clips(project) == 0
    whole = _sounds(project / "clips")
    assert whole == {n: "unconfirmed" if n in ("001_a.mp4", "003_c.mp4") else None for n in NAMES}

    first = _Encoder(monkeypatch, quiet={"001_a.mp4", "003_c.mp4"}, stop_at="003_c.mp4")
    assert _clips(project, "--force") == 130
    assert first.encoded == ["001_a.mp4", "002_b.mp4"]
    done = json.loads((_resume_dir(project) / "resume.json").read_text(encoding="utf-8"))
    assert done["clips"]["001_a.mp4"]["sound"] == "unconfirmed"
    assert done["clips"]["002_b.mp4"]["sound"] is None

    second = _Encoder(monkeypatch, quiet={"001_a.mp4", "003_c.mp4"})
    assert _clips(project, "--force") == 0
    assert second.encoded == ["003_c.mp4", "004_d.mp4"]  # 001 and 002 taken over
    assert _sounds(project / "clips") == whole


def test_a_resume_record_without_sound_is_encoded_again(home, monkeypatch):
    """A record of an earlier version cannot tell an unconfirmed clip: it is exported again."""
    project = _project(home)
    _Encoder(monkeypatch, quiet={"001_a.mp4"}, stop_at="003_c.mp4")
    assert _clips(project) == 130
    path = _resume_dir(project) / "resume.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["clips"]["001_a.mp4"]["sound"]
    path.write_text(json.dumps(data), encoding="utf-8")
    second = _Encoder(monkeypatch, quiet={"001_a.mp4"})
    assert _clips(project) == 0
    assert second.encoded == ["001_a.mp4", "003_c.mp4", "004_d.mp4"]
    assert _sounds(project / "clips")["001_a.mp4"] == "unconfirmed"


def _extend(folder: Path, out: Path) -> int:
    argv = ["extend", str(folder), "--seconds", "1", "--no-speech-aware", "--out", str(out)]
    return cli.main([*argv, "--force"] if out == folder else argv)


def test_extend_in_place_follows_the_new_export(home, monkeypatch):
    project = _project(home)
    folder = project / "clips"
    _Encoder(monkeypatch, quiet={"001_a.mp4"})
    assert _clips(project) == 0
    # the extended clips are new exports: 001 now has sound, 002 now has none confirmed
    _Encoder(monkeypatch, quiet={"002_b.mp4"})
    assert _extend(folder, folder) == 0
    assert _sounds(folder) == {n: "unconfirmed" if n == "002_b.mp4" else None for n in NAMES}
    assert all("sound" not in e for e in _entries(folder) if e["file"] != "002_b.mp4")


def test_extend_to_a_new_folder_and_its_resume_carry_the_field(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    out = project / "clips_x"
    _Encoder(monkeypatch, quiet={"001_a.mp4"}, stop_at="003_c.mp4")
    assert _extend(project / "clips", out) == 130
    again = _Encoder(monkeypatch)  # 001 is taken over: its sound as it was recorded
    assert _extend(project / "clips", out) == 0
    assert again.encoded == ["003_c.mp4", "004_d.mp4"]
    assert _sounds(out) == {n: "unconfirmed" if n == "001_a.mp4" else None for n in NAMES}


def test_extend_reuse_copies_the_field_of_the_copied_clip(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    first = project / "clips_x"
    _Encoder(monkeypatch, quiet={"001_a.mp4"})
    assert _extend(project / "clips", first) == 0
    second = project / "clips_y"
    again = _Encoder(monkeypatch)
    argv = ["extend", str(project / "clips"), "--seconds", "1", "--no-speech-aware"]
    assert cli.main([*argv, "--out", str(second), "--reuse", str(first)]) == 0
    assert again.encoded == []  # all copied: the same files, as their entries have them
    assert _sounds(second) == _sounds(first)


def test_an_unreadable_clip_gets_the_field_and_no_other_does(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch, quiet={"002_b.mp4"}, unread={"003_c.mp4"})
    assert _clips(project) == 0
    assert _sounds(project / "clips") == {
        "001_a.mp4": None,
        "002_b.mp4": "unconfirmed",
        "003_c.mp4": "unreadable",
        "004_d.mp4": None,
    }


def test_both_marks_on_one_clip_give_unreadable():
    """The warnings exclude each other in export_clip_checked; if both flags were set, the
    stronger statement (the sound is there but unreadable) is the mark."""
    sound = encode.ClipSound(silent=True, unconfirmed=True, unread=True)
    assert sound.mark == "unreadable"
    assert encode.ClipSound(silent=True, unread=True).mark == "unreadable"  # the usual case
    assert encode.ClipSound(silent=True, unconfirmed=True).mark == "unconfirmed"
    assert encode.ClipSound().mark is None


def test_a_resumed_run_keeps_the_unreadable_mark(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch, unread={"001_a.mp4"}, stop_at="003_c.mp4")
    assert _clips(project) == 130
    done = json.loads((_resume_dir(project) / "resume.json").read_text(encoding="utf-8"))
    assert done["clips"]["001_a.mp4"]["sound"] == "unreadable"
    second = _Encoder(monkeypatch)
    assert _clips(project) == 0
    assert second.encoded == ["003_c.mp4", "004_d.mp4"]
    assert _sounds(project / "clips")["001_a.mp4"] == "unreadable"


def test_extend_sets_and_carries_the_unreadable_mark(home, monkeypatch):
    project = _project(home)
    folder = project / "clips"
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    out = project / "clips_x"
    _Encoder(monkeypatch, unread={"001_a.mp4"}, stop_at="003_c.mp4")
    assert _extend(folder, out) == 130
    _Encoder(monkeypatch)
    assert _extend(folder, out) == 0
    assert _sounds(out) == {n: "unreadable" if n == "001_a.mp4" else None for n in NAMES}
    _Encoder(monkeypatch, unread={"002_b.mp4"})
    assert _extend(folder, folder) == 0  # in place: the new exports decide
    assert _sounds(folder) == {n: "unreadable" if n == "002_b.mp4" else None for n in NAMES}


def test_the_json_clip_rows_have_the_field(home, monkeypatch, capsys):
    project = _project(home)
    _Encoder(monkeypatch, quiet={"002_b.mp4"})
    capsys.readouterr()
    assert _clips(project, "--json") == 0
    rows = json.loads(capsys.readouterr().out)["outputs"]["clips"]
    assert [r.get("sound") for r in rows] == [None, "unconfirmed", None, None]
    assert ["sound" in r for r in rows] == [False, True, False, False]


@pytest.mark.parametrize(
    "value", [None, "unconfirmed", "something-new"], ids=["old", "only-unconfirmed", "future"]
)
def test_readers_take_a_manifest_without_the_key_or_with_another_value(home, monkeypatch, value):
    project = _project(home)
    folder = project / "clips"
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for e in manifest["clips"]:
        e.pop("sound", None)
        if value is not None:
            e["sound"] = value
    folders.save_manifest(folder, manifest)  # as Cutpoint wrote it: its stamp matches
    files = clip_files(folder)
    assert sorted(planning.manifest_entries(folder, files)) == NAMES
    assert len(assemble.baked_fades(folder, files)) == len(NAMES)
    assert assemble.exact_clips(folder, files) == [False] * len(NAMES)
    planning.report_clips(folder)  # not active: nothing to report, nothing read
    # extend reads it, and its new exports decide the field
    _Encoder(monkeypatch)
    assert _extend(folder, folder) == 0
    assert all("sound" not in e for e in _entries(folder))


# -- export_clip_checked: what it tells its callers ---------------------------------------------


@pytest.mark.parametrize(
    ("unconfirmed", "unread", "said"),
    [(True, False, True), (False, True, False), (False, False, False)],
    ids=["unconfirmed", "unreadable", "with-sound"],
)
def test_export_tells_unconfirmed_only_with_the_warning(
    monkeypatch, tmp_path, unconfirmed, unread, said
):
    warned: list[str] = []

    def export_checked(*args):
        sound = args[-1]
        sound.unconfirmed = unconfirmed
        sound.silent = unconfirmed or unread  # silence made for the clip
        args[4].write_bytes(b"clip")

    monkeypatch.setattr(encode, "_export_checked", export_checked)
    monkeypatch.setattr(encode, "_clip_tracks", lambda *_a: [0, 1])
    monkeypatch.setattr(encode, "warn_if_unread", lambda *_a: unread)
    monkeypatch.setattr(encode, "warn_unconfirmed", lambda name, _src: warned.append(name))
    info = type("Info", (), {"audio_streams": 2})()
    sound = encode.ClipSound()
    out = tmp_path / "001.mp4"
    rec = encode.export_clip_checked(
        tmp_path / "src.ts", info, 0.0, 2.0, out, None, False, sound=sound
    )
    assert rec is None and out.read_bytes() == b"clip"
    assert sound.unconfirmed is said
    assert sound.unread is unread
    assert sound.mark == ("unconfirmed" if said else "unreadable" if unread else None)
    assert warned == (["001.mp4"] if said else [])
