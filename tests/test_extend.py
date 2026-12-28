"""``cutpoint extend``: which file a manifest entry is read from; subtitles of the new range."""

from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import test_case_blind_folder
from conftest import media_info, remap, stamp_manifest, write
from cutpoint import cache, extend, folders, jsonout, planning, runstate, sources, srt
from cutpoint.boundaries import SpeechSettings
from cutpoint.planning import Padding

FMT = {"width": 1920, "height": 1080, "fps": 30, "vertical": False}

blind = test_case_blind_folder.blind  # finds a name in any case, as a folder that folds it


@pytest.fixture
def reads(monkeypatch, fake_export) -> list[Path]:
    """Stub probe and the encoder (no ffmpeg); returns the files clips were encoded from."""
    encoded: list[Path] = []
    fake_export.content = b"encoded"
    fake_export.on_call = lambda call: encoded.append(call.arguments["src"])
    monkeypatch.setattr(extend, "probe", media_info)
    monkeypatch.setattr(planning.sources, "readable_range", lambda src, t, d: (0.0, d))
    return encoded


def _clips_dir(tmp_path: Path, **entry) -> Path:
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4")
    e = {"file": "001_a.mp4", "start": 10.0, "end": 20.0, "pick": {"start": 10.0, "end": 20.0}}
    e |= entry
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": [e]}))
    return clips


def _run(clips: Path, **kw) -> dict:
    out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False), **kw)
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"][0]


@pytest.mark.parametrize("case", ["stale-read-from", "remap-wins", "fallback-to-read-from"])
def test_extend_reads_the_source_through_remap_and_read_from_only_as_fallback(
    home, tmp_path, monkeypatch, reads, case
):
    orig, copy, other = tmp_path / "old" / "a.mp4", tmp_path / "new" / "a.mp4", tmp_path / "b.mp4"
    if case == "stale-read-from":  # the copy it read was deleted; the original is back
        write(orig)
        entry = {"source": str(orig), "read_from": str(tmp_path / "gone.mp4")}
        want, recorded = orig, None
    elif case == "remap-wins":  # source_remap reaches the moved footage
        write(copy)
        write(other)
        remap(home, monkeypatch, orig.parent, copy.parent)
        entry = {"source": str(orig), "read_from": str(other)}
        want, recorded = copy, str(copy)
    else:  # neither the original nor a remap target exists; the copy it read does
        write(copy)
        entry = {"source": str(orig), "read_from": str(copy)}
        want, recorded = copy, str(copy)

    new = _run(_clips_dir(tmp_path, **entry))

    assert reads == [want]
    assert new.get("read_from") == recorded


def test_extend_reuse_copies_unchanged_clips_when_only_the_file_read_differs(tmp_path, reads):
    orig = write(tmp_path / "a.mp4")
    prior = tmp_path / "proj" / "earlier"
    write(prior / "001_a.mp4", "earlier")
    entry = {"file": "001_a.mp4", "source": str(orig), "start": 9.0, "end": 21.0}
    entry["pick"] = {"start": 10.0, "end": 20.0}
    entry |= {"read_from": str(tmp_path / "copy.mp4"), "audio_fade": 0.25}
    entry["audio_mix"] = extend.AUDIO_MIX_VERSION
    write(prior / "manifest.json", json.dumps({"format": FMT, "clips": [entry]}))

    out = extend.extend_clips(
        _clips_dir(tmp_path, source=str(orig)),
        Padding(1.0, 1.0),
        speech=SpeechSettings(enabled=False),
        reuse_dir=prior,
    )

    assert reads == []
    assert (out / "001_a.mp4").read_text(encoding="utf-8") == "earlier"


@pytest.mark.parametrize(
    ("mix", "copied"),
    [
        (extend.AUDIO_MIX_VERSION, True),
        (extend.AUDIO_MIX_VERSION - 1, False),
        (None, False),  # a manifest from before the version was recorded
        ("old", False),  # unreadable: encoded again, no crash
    ],
)
def test_extend_reuse_encodes_a_clip_made_with_another_audio_mix_again(
    tmp_path, reads, mix, copied
):
    """``extend --reuse`` copied clips made before an audio fix, which kept the old sound
    (#1940); the new manifest records the audio mix of each clip."""
    orig = write(tmp_path / "a.mp4")
    prior = tmp_path / "proj" / "earlier"
    write(prior / "001_a.mp4", "earlier")
    entry = {"file": "001_a.mp4", "source": str(orig), "start": 9.0, "end": 21.0}
    entry |= {"pick": {"start": 10.0, "end": 20.0}, "audio_fade": 0.25}
    entry |= {} if mix is None else {"audio_mix": mix}
    write(prior / "manifest.json", json.dumps({"format": FMT, "clips": [entry]}))

    out = extend.extend_clips(
        _clips_dir(tmp_path, source=str(orig)),
        Padding(1.0, 1.0),
        speech=SpeechSettings(enabled=False),
        reuse_dir=prior,
    )

    assert (reads == []) is copied
    assert (out / "001_a.mp4").read_text(encoding="utf-8") == ("earlier" if copied else "encoded")
    assert _manifest(out)["audio_mix"] == extend.AUDIO_MIX_VERSION


@pytest.mark.parametrize(("entry", "on"), [({}, True), ({"speech_aware": False}, False)])
def test_extend_header_speech_aware_is_off_when_every_clip_turned_it_off(
    tmp_path, monkeypatch, reads, entry, on
):
    monkeypatch.setattr(extend, "speech_pass", lambda *a, **kw: {})
    clips = _clips_dir(tmp_path, source=str(write(tmp_path / "a.mp4")), **entry)
    out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings())
    doc = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert doc["speech_aware"] == SpeechSettings().to_json() | {"enabled": on}
    assert doc["clips"][0].get("speech_aware", True) is on  # the clip's record as it was


WORDS = [{"start": 9.4, "end": 9.8, "word": "early."}, {"start": 20.2, "end": 20.6, "word": "late"}]


def _srt_clips(tmp_path: Path, srt_file: str | None = "001_a.srt") -> Path:
    """One clip (10-20 s of a.mp4) with an .srt of the old range, listed unless ``srt_file``
    is None."""
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4")
    write(clips / "001_a.srt", srt.format_srt([(0.0, 1.0, "stale")]))
    e = {"file": "001_a.mp4", "source": str(write(tmp_path / "a.mp4")), "start": 10.0}
    e |= {"end": 20.0, "pick": {"start": 10.0, "end": 20.0}}
    e |= {"srt": srt_file} if srt_file else {}
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": [e]}))
    return clips


def _manifest(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["clips"][0]


@pytest.mark.parametrize("where", ["in-place", "other-out"])
def test_extend_writes_each_clips_srt_for_its_new_range(tmp_path, monkeypatch, reads, where):
    clips = _srt_clips(tmp_path)
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: WORDS)
    out = clips if where == "in-place" else tmp_path / "proj" / "ext"
    stamp_manifest(clips)  # as Cutpoint wrote it
    _run(clips, out_dir=out, force=True)
    # padded by 1 s on each side (9-21 s): both words are in, timed from 9 s
    want = srt.format_srt(srt.clip_cues(WORDS, 9.0, 21.0))
    assert want.startswith("1\n00:00:00,400 --> ")
    assert "late" in want
    assert (out / "001_a.srt").read_text(encoding="utf-8") == want
    assert _manifest(out)["srt"] == "001_a.srt"
    if where == "other-out":  # the input folder is left as it was
        assert "stale" in (clips / "001_a.srt").read_text(encoding="utf-8")


def test_extend_in_place_without_a_transcript_removes_its_old_srt(tmp_path, monkeypatch, reads):
    clips = _srt_clips(tmp_path)
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)
    stamp_manifest(clips)  # as Cutpoint wrote it
    _run(clips, out_dir=clips, force=True)
    assert not (clips / "001_a.srt").exists()  # listed, so an earlier run's: stale timing
    assert "srt" not in _manifest(clips)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows locks a folder that is open")
def test_extend_in_place_with_the_clips_folder_open_elsewhere_names_it_and_stops(tmp_path, reads):
    """A folder held by another program stopped the run with a raw [WinError 32] (#1961)."""
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    clips = _srt_clips(tmp_path)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(str(clips), 0x80000000, 0, None, 3, 0x02000000, None)
    assert handle not in (None, wintypes.HANDLE(-1).value)
    try:
        with pytest.raises(PermissionError) as err:
            _run(clips, out_dir=clips, force=True)
    finally:
        kernel.CloseHandle(handle)
    assert str(clips) in str(err.value) and "Close it and re-run" in str(err.value)
    assert "WinError" not in str(err.value)
    assert reads == []  # nothing was exported


def test_extend_in_place_ignores_a_folder_named_like_the_srt_of_a_clip_without_a_transcript(
    tmp_path, monkeypatch, reads
):
    """extend in place refused a folder named like a clip's .srt (Cannot replace ...) even
    when that clip gets no .srt because its source has no cached transcript."""
    clips = _srt_clips(tmp_path)
    data = json.loads((clips / "manifest.json").read_text(encoding="utf-8"))
    src = data["clips"][0]["source"]
    data["clips"].append(
        {
            "file": "002_b.mp4",
            "source": src,
            "start": 30.0,
            "end": 40.0,
            "pick": {"start": 30.0, "end": 40.0},
        }
    )
    write(clips / "manifest.json", json.dumps(data))
    write(clips / "002_b.mp4", "old")
    (clips / "002_b.srt").mkdir()  # not listed: a folder the user made
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)

    stamp_manifest(clips)  # as Cutpoint wrote it
    out = extend.extend_clips(
        clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False), out_dir=clips, force=True
    )

    assert (clips / "002_b.srt").is_dir()
    assert (out / "002_b.mp4").read_text(encoding="utf-8") == "encoded"
    doc = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert [c["file"] for c in doc] == ["001_a.mp4", "002_b.mp4"]
    assert "srt" not in doc[1]  # no transcript: no .srt written for it


def test_extend_never_overwrites_an_srt_the_manifest_does_not_list(
    tmp_path, monkeypatch, reads, caplog
):
    clips = _srt_clips(tmp_path, srt_file=None)  # 001_a.srt made by hand
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: WORDS)
    stamp_manifest(clips)  # as Cutpoint wrote it
    _run(clips, out_dir=clips, force=True)
    assert "stale" in (clips / "001_a.srt").read_text(encoding="utf-8")
    assert "srt" not in _manifest(clips)
    assert any(r.levelname == "WARNING" and "001_a.srt" in r.message for r in caplog.records)


def test_extend_removes_the_listed_srt_of_a_clip_deleted_during_review(
    tmp_path, monkeypatch, reads
):
    clips = out = _srt_clips(tmp_path)  # in place; --out is the next test
    src = _manifest(clips)["source"]
    # out holds an earlier run's 001_a and 002_b; 002_b.mp4 was deleted during review
    write(out / "002_b.srt", "old")
    write(out / "notes.srt", "mine")  # not listed: made by hand
    entries = [
        {
            "file": "001_a.mp4",
            "source": src,
            "start": 10.0,
            "end": 20.0,
            "pick": {"start": 10.0, "end": 20.0},
            "srt": "001_a.srt",
        },
        {
            "file": "002_b.mp4",
            "source": src,
            "start": 30.0,
            "end": 40.0,
            "pick": {"start": 30.0, "end": 40.0},
            "srt": "002_b.srt",
        },
    ]
    write(out / "manifest.json", json.dumps({"format": FMT, "clips": entries}))
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: WORDS)

    stamp_manifest(out)  # as Cutpoint wrote it
    _run(clips, out_dir=out, force=True)

    assert not (out / "002_b.srt").exists()  # listed by the old manifest, its clip gone
    assert (out / "notes.srt").read_text(encoding="utf-8") == "mine"
    files = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert [e["file"] for e in files] == ["001_a.mp4"]
    assert "late" in (out / "001_a.srt").read_text(encoding="utf-8")


def test_extend_out_force_removes_a_listed_clip_it_does_not_re_export_and_its_srt(
    tmp_path, monkeypatch, reads, caplog
):
    """Like clips --force: out's earlier 002_b (deleted from the input during review) is
    listed by out's manifest, so it goes with its .srt instead of staying unlisted."""
    clips = _srt_clips(tmp_path)
    out = tmp_path / "proj" / "ext"
    src = _manifest(clips)["source"]
    for n in ("001_a.mp4", "001_a.srt", "002_b.mp4", "002_b.srt"):
        write(out / n, "old")
    write(out / "009_mine.mp4", "mine")  # not listed: added by hand
    write(out / ".001_x.part.mp4", "partial")  # left by a killed run: kept until step 4
    entries = [
        {
            "file": "001_a.mp4",
            "source": src,
            "start": 10.0,
            "end": 20.0,
            "pick": {"start": 10.0, "end": 20.0},
            "srt": "001_a.srt",
        },
        {
            "file": "002_b.mp4",
            "source": src,
            "start": 30.0,
            "end": 40.0,
            "pick": {"start": 30.0, "end": 40.0},
            "srt": "002_b.srt",
        },
    ]
    write(out / "manifest.json", json.dumps({"format": FMT, "clips": entries}))
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: WORDS)

    stamp_manifest(out)  # as Cutpoint wrote it
    _run(clips, out_dir=out, force=True)

    assert sorted(p.name for p in out.iterdir()) == [
        ".001_x.part.mp4",  # the swap deletes only what the manifest records
        "001_a.mp4",
        "001_a.srt",
        "009_mine.mp4",
        "manifest.json",
    ]
    assert (out / "009_mine.mp4").read_text(encoding="utf-8") == "mine"
    files = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert [e["file"] for e in files] == ["001_a.mp4"]
    assert "002_b" not in caplog.text
    assert any(  # the kept clip is named in a WARNING
        r.levelname == "WARNING"
        and "009_mine.mp4" in r.message
        and "the old manifest.json does not list them" in r.message
        for r in caplog.records
    )


@pytest.mark.parametrize("where", ["in-place", "other-out"])
def test_extend_without_a_transcript_removes_the_listed_srt_renamed_in_case(
    tmp_path, monkeypatch, reads, where, blind
):
    """The listed 001_a.srt (in place) or 001_a.mp4 and .srt (in out) were renamed to 001_A
    during review. 001_a.mp4 is written again with no transcript: its old .srt must go, not
    stay unlisted with the old timing."""
    clips = _srt_clips(tmp_path)
    blind(clips)
    if where == "in-place":
        out = clips
        stamp_manifest(out)  # as Cutpoint wrote it
        (clips / "001_a.srt").rename(clips / "001_A.srt")
    else:
        out = tmp_path / "proj" / "ext"
        blind(out)
        write(out / "001_a.mp4", "old")
        write(out / "001_a.srt", "old")
        write(out / "manifest.json", (clips / "manifest.json").read_text(encoding="utf-8"))
        stamp_manifest(out)  # as Cutpoint wrote it
        for n in ("001_a.mp4", "001_a.srt"):
            (out / n).rename(out / n.replace("_a", "_A"))
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)

    _run(clips, out_dir=out, force=True)

    assert sorted(p.name for p in out.iterdir()) == ["001_a.mp4", "manifest.json"]
    assert (out / "001_a.mp4").read_text(encoding="utf-8") == "encoded"


def test_extend_in_place_keeps_a_clip_renamed_in_case_only_and_its_srt(
    tmp_path, monkeypatch, reads, caplog, blind
):
    """The manifest lists 002_Joke; review renamed it 002_joke. It has no entry, so it is not
    re-exported, and the listed name must not remove it on a case-insensitive file system."""
    clips = _srt_clips(tmp_path)
    blind(clips)
    write(clips / "002_joke.mp4", "renamed")
    write(clips / "002_joke.srt", "renamed subs")
    data = json.loads((clips / "manifest.json").read_text(encoding="utf-8"))
    src = data["clips"][0]["source"]
    data["clips"].append(
        {
            "file": "002_Joke.mp4",
            "source": src,
            "start": 30.0,
            "end": 40.0,
            "pick": {"start": 30.0, "end": 40.0},
            "srt": "002_Joke.srt",
        }
    )
    write(clips / "manifest.json", json.dumps(data))
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: WORDS)

    stamp_manifest(clips)  # as Cutpoint wrote it
    _run(clips, out_dir=clips, force=True)

    assert (clips / "002_joke.mp4").read_text(encoding="utf-8") == "renamed"
    assert (clips / "002_joke.srt").read_text(encoding="utf-8") == "renamed subs"
    # In place it stays in the folder (and in the edit): a Kept warning, not "skipped".
    assert (
        f"Kept 002_joke.mp4 in {clips.absolute()}: Cutpoint exported 002_joke.mp4 as 002_Joke.mp4 "
        "(renamed in case only)"
    ) in caplog.text
    assert "skipped" not in caplog.text


@pytest.mark.parametrize(("language", "word"), [(None, "hello"), ("de", "hallo")])
def test_extend_subtitles_from_the_transcript_of_the_analysis_language(
    home, tmp_path, reads, language, word
):
    """#371: the project's highlights.json settings.language picks the cached transcript."""
    clips = _srt_clips(tmp_path)
    src = tmp_path / "a.mp4"
    for name, text in (("transcript-small.json", "hello"), ("transcript-small-de.json", "hallo")):
        segment = {"start": 12.0, "end": 12.4, "text": text,
                   "words": [{"start": 12.0, "end": 12.4, "word": text}]}  # fmt: skip
        cache.save_json(cache.source_dir(src) / name, [segment])
    write(clips.parent / "highlights.json", json.dumps({"settings": {"language": language}}))
    _run(clips, out_dir=tmp_path / "proj" / "ext")
    assert word in (tmp_path / "proj" / "ext" / "001_a.srt").read_text(encoding="utf-8")


def test_extend_keeps_an_exact_clip_at_its_own_edges_and_short_fade(
    tmp_path, monkeypatch, fake_export
):
    """A word splice (manifest ``exact``) gets no padding, not from ``--extend`` nor from
    ``--clip-override``, and keeps its 10 ms fade; a normal clip next to it is padded."""
    fades: dict[str, float] = {}
    fake_export.content = b"encoded"

    def record(call):
        fades[call.arguments["out"].name] = call.arguments["audio_fade"]

    fake_export.on_call = record
    monkeypatch.setattr(extend, "probe", media_info)
    monkeypatch.setattr(planning.sources, "readable_range", lambda src, t, d: (0.0, d))
    monkeypatch.setattr(sources, "source_words", lambda *_a: None)
    src = str(write(tmp_path / "a.mp4"))
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4")
    write(clips / "002_word.mp4")
    entries = [
        {
            "file": "001_a.mp4",
            "source": src,
            "start": 10.0,
            "end": 20.0,
            "pick": {"start": 10.0, "end": 20.0},
            "audio_fade": 0.25,
        },
        {
            "file": "002_word.mp4",
            "source": src,
            "start": 30.0,
            "end": 30.12,
            "pick": {"start": 30.0, "end": 30.12},
            "exact": True,
        }
        | {"audio_fade": 0.01, "speech_aware": False, "smart_tail": False},
    ]
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": entries}))
    out = extend.extend_clips(
        clips,
        Padding(1.0, 1.0),
        speech=SpeechSettings(enabled=False),
        clip_overrides={"002_*": {"extend": 2.0}},
    )
    plain, word = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert (plain["start"], plain["end"], plain["audio_fade"]) == (9.0, 21.0, 0.25)
    assert (word["start"], word["end"], word["exact"]) == (30.0, 30.12, True)
    assert word["audio_fade"] == 0.01
    assert fades == {"001_a.mp4": 0.25, "002_word.mp4": 0.01}


def test_extend_rejects_a_manifest_without_a_format(tmp_path):
    """A229: a clean error, not a KeyError."""
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4")
    write(clips / "manifest.json", json.dumps({"clips": []}))
    with pytest.raises(ValueError, match=r"manifest.json is not a clips manifest"):
        extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))


def test_extend_rejects_a_manifest_entry_without_a_range(tmp_path):
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4")
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": [{"file": "001_a.mp4"}]}))
    with pytest.raises(ValueError, match=r"manifest.json is not a clips manifest"):
        extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))


@pytest.mark.parametrize(("fps", "rate"), [(30, 30), ("30000/1001", Fraction(30000, 1001))])
def test_extend_keeps_the_manifests_rate_old_or_fractional(tmp_path, reads, fake_export, fps, rate):
    """#2186: an old manifest's int rate and a new "n/d" one reach the encoder and the new
    manifest as they were, and ``--reuse`` from a folder of the same rate copies its clips."""
    src = write(tmp_path / "a.mp4")
    fmt_d = FMT | {"fps": fps}
    clips = _clips_dir(tmp_path, source=str(src))
    doc = json.loads((clips / "manifest.json").read_text(encoding="utf-8")) | {"format": fmt_d}
    write(clips / "manifest.json", json.dumps(doc))
    got: list = []
    fake_export.on_call = lambda c: got.append(c.arguments["fmt"].fps)
    out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))
    assert got == [rate] and type(got[0]) is type(rate)
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["format"] == fmt_d
    again = extend.extend_clips(
        clips,
        Padding(1.0, 1.0),
        out_dir=tmp_path / "again",
        speech=SpeechSettings(enabled=False),
        reuse_dir=out,
    )
    assert len(got) == 1 and (again / "001_a.mp4").read_bytes() == b"encoded"  # copied


@pytest.mark.parametrize("bad", ["30/0", "29.97", 29.97])
def test_extend_rejects_a_manifest_with_an_unreadable_rate(tmp_path, bad):
    """#2186: a clean error, not the ValueError of ``int("30000/1001")`` or a traceback; the
    manifest is left as it was (a rate ``rate_json`` never writes is not written back)."""
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4")
    entry = {"file": "001_a.mp4", "source": "a.mp4", "start": 1.0, "end": 2.0}
    text = json.dumps({"format": FMT | {"fps": bad}, "clips": [entry]})
    write(clips / "manifest.json", text)
    with pytest.raises(ValueError, match=r"manifest.json is not a clips manifest \(not a frame"):
        extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))
    assert (clips / "manifest.json").read_text(encoding="utf-8") == text


def test_extend_reuse_manifest_entry_without_start_is_not_reused(home, tmp_path, reads):
    src = tmp_path / "a.mp4"
    write(src)
    clips = _clips_dir(tmp_path, source=str(src))
    reuse = tmp_path / "proj" / "earlier"
    write(reuse / "001_a.mp4")
    write(
        reuse / "manifest.json",
        json.dumps({"format": FMT, "clips": [{"file": "001_a.mp4", "source": str(src)}]}),
    )
    out = extend.extend_clips(
        clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False), reuse_dir=reuse
    )
    assert (out / "001_a.mp4").exists()


def test_extend_refuses_a_manifest_entry_without_a_pick(reads, tmp_path) -> None:
    clips = _clips_dir(tmp_path, source=str(write(tmp_path / "a.mp4")))
    doc = json.loads((clips / "manifest.json").read_text(encoding="utf-8"))
    del doc["clips"][0]["pick"]
    write(clips / "manifest.json", json.dumps(doc))
    with pytest.raises(ValueError, match=r"no pick.*export the clips again"):
        extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))
    assert reads == []


@pytest.mark.parametrize(
    ("gap", "want_end", "want_start"),
    [
        (0.0, 20.0, 20.0),  # touching: no padding crosses the join
        (1.0, 20.5, 20.5),  # nearby: the 1 s gap is shared half/half
        (10.0, 21.0, 29.0),  # isolated: each clip keeps its full 1 s
    ],
)
def test_extend_shares_the_gap_between_clips_of_one_source(
    tmp_path, reads, gap, want_end, want_start
):
    """Padding must not make two clips of one source repeat the same footage (#1499): extend
    shares the gap between their picks as clip planning does (#1475)."""
    src = write(tmp_path / "a.mp4")
    clips = tmp_path / "proj" / "clips"
    entries = []
    for name, (t0, t1) in zip(
        ("001_a.mp4", "002_b.mp4"), ((10.0, 20.0), (20.0 + gap, 30.0 + gap)), strict=True
    ):
        write(clips / name)
        pick = {"start": t0, "end": t1}
        entries.append({"file": name, "source": str(src), "start": t0, "end": t1, "pick": pick})
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": entries}))

    out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))

    first, second = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert (first["end"], second["start"]) == (want_end, want_start)


def test_extend_gives_an_isolated_clip_its_full_extension(tmp_path, reads):
    """A lone clip of its source has no neighbour to share padding with (#1499): it keeps its
    full extension on both sides."""
    src = write(tmp_path / "a.mp4")
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4")
    entry = {"file": "001_a.mp4", "source": str(src), "start": 10.0, "end": 20.0}
    entry["pick"] = {"start": 10.0, "end": 20.0}
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": [entry]}))

    out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))

    (only,) = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert (only["start"], only["end"]) == (9.0, 21.0)


def _two_clips(tmp_path: Path, **entry) -> Path:
    src = tmp_path / "a.mp4"
    write(src)
    clips = tmp_path / "proj" / "clips"
    entries = []
    for i, name in enumerate(("001_a.mp4", "002_b.mp4")):
        write(clips / name)
        t = 10.0 + 20 * i
        entries.append(
            {"file": name, "source": str(src), "start": t, "end": t + 10,
             "pick": {"start": t, "end": t + 10}} | entry
        )  # fmt: skip
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": entries}))
    return clips


@pytest.fixture
def peak_spy(monkeypatch) -> list[tuple[list[str], str]]:
    """``clips.peak_filters`` recorded: ``(names of the plans, preset)`` per call; each plan
    gets ``,acompressor=x`` and a 1.5 dB makeup."""
    calls: list[tuple[list[str], str]] = []

    def spy(plans, preset, pano):
        calls.append(([p.name for p in plans], preset))
        return [",acompressor=x"] * len(plans), [1.5] * len(plans)

    real = extend.extend_clips

    def with_spy(*a, **kw):
        kw.setdefault("parallel", extend.ParallelExport(lambda n, p: 1, lambda p: None, None, spy))
        return real(*a, **kw)

    monkeypatch.setattr(extend, "extend_clips", with_spy)
    return calls


def _peaks_manifest(clips: Path, preset: str | None, per_clip: bool = True) -> None:
    doc = json.loads((clips / "manifest.json").read_text(encoding="utf-8"))
    if preset:
        doc["compress_peaks"] = preset
    for e in doc["clips"]:
        if preset and per_clip:
            e["compress_peaks"], e["compress_peaks_makeup_db"] = preset, 6.5
    write(clips / "manifest.json", json.dumps(doc))


def test_extend_applies_the_manifests_compress_peaks_again(tmp_path, reads, fake_export, peak_spy):
    clips = _two_clips(tmp_path)
    _peaks_manifest(clips, "light")
    got: list = []
    fake_export.on_call = lambda c: got.append((c.arguments["out"].name, c.arguments["peaks"]))
    with jsonout.run("extend") as res:
        out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))
    assert peak_spy == [(["001_a.mp4", "002_b.mp4"], "light")]  # measured on the new spans
    assert sorted(got) == [("001_a.mp4", ",acompressor=x"), ("002_b.mp4", ",acompressor=x")]
    doc = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert doc["compress_peaks"] == "light"
    assert [(e["compress_peaks"], e["compress_peaks_makeup_db"]) for e in doc["clips"]] == [
        ("light", 1.5)
    ] * 2  # the new makeup, not the old 6.5
    assert res.warnings == []  # no "dropped" warning any more


def test_extend_reads_the_preset_of_a_manifest_that_records_it_per_clip_only(
    tmp_path, reads, peak_spy
):
    clips = _two_clips(tmp_path, compress_peaks="strong")
    _run(clips)
    assert [c[1] for c in peak_spy] == ["strong"]


def test_extend_with_a_peaks_manifest_needs_the_peak_filters_hook(tmp_path, reads, monkeypatch):
    clips = _two_clips(tmp_path)
    _peaks_manifest(clips, "light")
    with pytest.raises(ValueError, match="needs peak_filters"):
        extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))


@pytest.mark.parametrize("preset", [None, "off"])
def test_extend_keeps_a_manifest_without_peaks_uncompressed(
    tmp_path, reads, fake_export, peak_spy, preset
):
    clips = _two_clips(tmp_path)
    if preset:
        _peaks_manifest(clips, preset, per_clip=False)
    got: list = []
    fake_export.on_call = lambda c: got.append(c.arguments["peaks"])
    out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))
    assert peak_spy == [] and got == ["", ""]
    entries = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert not any("compress_peaks" in e or "compress_peaks_makeup_db" in e for e in entries)


def test_extend_gives_a_360_clip_its_peak_filter_too(tmp_path, monkeypatch, reads, peak_spy):
    from cutpoint.pano import render  # noqa: PLC0415

    got: list = []

    class FakePano:  # the PanoExporter parts extend uses
        def __init__(self, *_a, **_kw) -> None:
            self.fmt = self.paths_dir = None

        def inputs(self, _source, _mode):
            return []

        def export(self, _source, _start, _end, out, **kw):
            got.append(kw["peaks"])
            out.write_bytes(b"360")
            return None, {"mode": "sdk", "path_file": None}, None

    monkeypatch.setattr(render, "PanoExporter", FakePano)
    monkeypatch.setattr(extend, "warn_pano_sources", lambda recs, out: None)
    clips = _two_clips(tmp_path)
    _peaks_manifest(clips, "light")
    doc = json.loads((clips / "manifest.json").read_text(encoding="utf-8"))
    doc["clips"][0]["pano"] = {"mode": "sdk", "path_file": None}
    write(clips / "manifest.json", json.dumps(doc))
    out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))
    assert got == [",acompressor=x"]  # the 360 clip; the flat one went through the encoder
    entries = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert all(e["compress_peaks"] == "light" for e in entries)


def test_extend_never_copies_a_compressed_clip_from_the_reuse_folder(tmp_path, reads, peak_spy):
    clips = _two_clips(tmp_path)
    proj = tmp_path / "proj"
    pad = Padding(1.0, 1.0)
    quiet = SpeechSettings(enabled=False)
    earlier = extend.extend_clips(clips, pad, speech=quiet, out_dir=proj / "earlier")
    reads.clear()

    def reused(out_dir: Path) -> int:
        out = extend.extend_clips(clips, pad, speech=quiet, out_dir=out_dir, reuse_dir=earlier)
        return json.loads((out / "manifest.json").read_text(encoding="utf-8"))["reused"]

    assert reused(proj / "control") == 2  # without peaks the unchanged clips are copied
    assert reads == []
    _peaks_manifest(clips, "light")
    assert reused(proj / "peaks") == 0  # with peaks they are measured and encoded again
    assert len(reads) == 2


def test_extend_refuses_a_non_empty_folder_with_the_clips_hint(tmp_path, reads):
    clips = _two_clips(tmp_path)
    write(tmp_path / "proj" / "out" / "x.mp4")
    with pytest.raises(FileExistsError, match=re.escape(runstate.force_hint())):
        _run(clips, out_dir=tmp_path / "proj" / "out")


def test_extend_checks_its_360_clips_for_mixed_sources_as_clips_does(tmp_path, monkeypatch, reads):
    pano: list = []
    monkeypatch.setattr(extend, "warn_pano_sources", lambda recs, out: pano.append((recs, out)))
    out = extend.extend_clips(
        _two_clips(tmp_path), Padding(1.0, 1.0), speech=SpeechSettings(enabled=False)
    )
    assert pano == [([("001_a.mp4", None), ("002_b.mp4", None)], out)]  # flat: no 360 record


def test_extend_passes_the_new_360_record_to_the_mixed_sources_check(tmp_path, monkeypatch, reads):
    from cutpoint.pano import render  # noqa: PLC0415

    new_rec = {"mode": "dfisheye", "path_file": None}

    class FakePano:  # the PanoExporter parts extend uses
        def __init__(self, *_a, **_kw) -> None:
            self.fmt = self.paths_dir = None

        def inputs(self, _source, _mode):
            return []

        def export(self, _source, _start, _end, out, **_kw):
            out.write_bytes(b"360")
            return None, new_rec, None

    monkeypatch.setattr(render, "PanoExporter", FakePano)
    pano: list = []
    monkeypatch.setattr(extend, "warn_pano_sources", lambda recs, out: pano.append((recs, out)))
    clips = _two_clips(tmp_path)
    manifest = json.loads((clips / "manifest.json").read_text(encoding="utf-8"))
    manifest["clips"][0]["pano"] = {"mode": "sdk", "path_file": None}
    write(clips / "manifest.json", json.dumps(manifest))
    out = extend.extend_clips(clips, Padding(1.0, 1.0), speech=SpeechSettings(enabled=False))
    assert pano == [([("001_a.mp4", new_rec), ("002_b.mp4", None)], out)]


def _joined_without_copy(monkeypatch, src: Path, join: float) -> None:
    """``src`` as a joined recording whose stream copy fails (ffprobe and ffmpeg stubbed): its
    verdict asks for a copy, its timing map has its first join ``join`` s into it (a jump
    ahead: before it no time occurs twice)."""
    from cutpoint import timing, tsrepair  # noqa: PLC0415

    cdir = cache.source_dir(src)
    verdict = tsrepair.Verdict(1, 30.0, 60.0, True, True)
    cache.save_json(cdir / tsrepair.TIMELINE_FILE, verdict.to_json())
    stream = {
        "index": 0,
        "kind": "video",
        "start": 1.4,
        "end": 31.4,
        "jumps": [[1.4 + join, 31.4 + join]],
    }
    cache.save_json(cdir / timing.MAP_FILE, {"version": timing.VERSION, "streams": [stream]})
    monkeypatch.setattr(tsrepair, "probe", lambda p: media_info(p, duration=30.0, fstart=1.4))

    def fails(*a, **kw):
        raise tsrepair.FFmpegError("boom")

    monkeypatch.setattr(tsrepair, "run_progress", fails)


@pytest.mark.parametrize("early", [True, False], ids=["one before the join", "all refused"])
def test_extend_refuses_a_clip_after_the_first_join_and_stops_padding_at_it(
    home, tmp_path, monkeypatch, reads, early
):
    """#2197, as clips: a recording without the stream copy it needs keeps its clips before its
    first join (20.5 s here) and their padding stops there; a clip that reaches it is not
    re-exported (a ``clip_after_join_refused`` warning), and when none is left the run fails
    before the folder is touched."""
    src = write(tmp_path / "rec.ts")
    _joined_without_copy(monkeypatch, src, 20.5)
    clips = tmp_path / "proj" / "clips"
    entries = []
    for name, start, end in [("001_a.mp4", 10.0, 20.0), ("002_b.mp4", 25.0, 28.0)][1 - early :]:
        write(clips / name)
        entries.append({"file": name, "source": str(src), "start": start, "end": end,
                        "pick": {"start": start, "end": end}})  # fmt: skip
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": entries}))
    out = tmp_path / "proj" / "out"

    with jsonout.run("extend") as session:
        if not early:
            with pytest.raises(ValueError, match="No clip could be exported: all 1 clip"):
                extend.extend_clips(
                    clips, Padding(1.0, 1.0), out_dir=out, speech=SpeechSettings(enabled=False)
                )
        else:
            extend.extend_clips(
                clips, Padding(1.0, 1.0), out_dir=out, speech=SpeechSettings(enabled=False)
            )

    refused = [w for w in session.warnings if w["code"] == "clip_after_join_refused"]
    assert [w["message"].split(":")[0] for w in refused] == [
        "Did not write 002_b.mp4 into the new folder"
    ]
    assert refused[0]["message"].endswith(
        "so it was not re-exported: run again once the copy can be made"
    )
    assert "first join of rec.ts (at 20.50 s)" in refused[0]["message"]
    if not early:
        assert not out.exists() and not reads
        return
    (entry,) = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert (entry["file"], entry["start"], entry["end"]) == ("001_a.mp4", 9.0, 20.5)
    assert sorted(p.name for p in out.glob("*.mp4")) == ["001_a.mp4"]


def test_extend_in_place_leaves_a_clip_after_the_first_join_as_it_is(
    home, tmp_path, monkeypatch, reads
):
    """#2197: ``extend --force`` in place removed a refused clip (listed, not written again, so
    the swap dropped it). It stays as it is, with its .srt, listed as it was; the clip before
    the join is extended, its padding stopping at the join (20.5 s)."""
    src = write(tmp_path / "rec.ts")
    _joined_without_copy(monkeypatch, src, 20.5)
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4", b"old a")
    write(clips / "002_b.mp4", b"old b")
    write(clips / "002_b.srt", "1\n00:00:00,000 --> 00:00:01,000\nhi\n")
    entries = [
        {"file": "001_a.mp4", "source": str(src), "start": 10.0, "end": 20.0,
         "pick": {"start": 10.0, "end": 20.0}},
        {"file": "002_b.mp4", "srt": "002_b.srt", "source": str(src), "start": 25.0,
         "end": 28.0, "pick": {"start": 25.0, "end": 28.0}},
    ]  # fmt: skip
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": entries}))
    stamp_manifest(clips)
    (was,) = [e for e in json.loads((clips / "manifest.json").read_bytes())["clips"]
              if e["file"] == "002_b.mp4"]  # fmt: skip
    files = {n: (clips / n).read_bytes() for n in ("002_b.mp4", "002_b.srt")}

    with jsonout.run("extend") as session:
        extend.extend_clips(
            clips,
            Padding(1.0, 1.0),
            out_dir=clips,
            force=True,
            speech=SpeechSettings(enabled=False),
        )

    (refused,) = [w for w in session.warnings if w["code"] == "clip_after_join_refused"]
    assert refused["message"].startswith("Left 002_b.mp4 as it is: it reaches the first join")
    assert {n: (clips / n).read_bytes() for n in files} == files
    a, b = json.loads((clips / "manifest.json").read_bytes())["clips"]
    assert (a["file"], a["start"], a["end"]) == ("001_a.mp4", 9.0, 20.5)
    assert (clips / "001_a.mp4").read_bytes() == b"encoded"
    assert b == was
    assert folders.recorded_stamps(clips)  # still Cutpoint's, the refused clip as recorded
    assert not [w for w in session.warnings if w["code"] == "kept_clips"]


def _refused_pair(tmp_path: Path, monkeypatch, b_file: bool = True) -> tuple[Path, Path]:
    """``(clips folder, rec.ts)``: 001_a (pick 10-18, exported to 22 by a tail) and 002_b
    (25-28) of a recording without its stream copy, first join at 20.5 s; stamped."""
    src = write(tmp_path / "rec.ts")
    _joined_without_copy(monkeypatch, src, 20.5)
    clips = tmp_path / "proj" / "clips"
    write(clips / "001_a.mp4", b"old a")
    if b_file:
        write(clips / "002_b.mp4", b"old b")
    entries = [
        {"file": "001_a.mp4", "source": str(src), "start": 10.0, "end": 22.0,
         "pick": {"start": 10.0, "end": 18.0}},
        {"file": "002_b.mp4", "source": str(src), "start": 25.0, "end": 28.0,
         "pick": {"start": 25.0, "end": 28.0}},
    ]  # fmt: skip
    write(clips / "manifest.json", json.dumps({"format": FMT, "clips": entries}))
    stamp_manifest(clips)
    return clips, src


def test_extend_refuses_on_the_picked_moment_and_stops_its_tail_at_the_join(
    home, tmp_path, monkeypatch, reads
):
    """#2197, as clips: a clip whose picked moment (10-18 s) ends before the join (20.5 s) but
    whose tail ran past it (to 22 s, exported before) is re-exported ending at the join, not
    refused; only 002_b, whose moment reaches the join, is."""
    clips, _ = _refused_pair(tmp_path, monkeypatch)
    out = tmp_path / "proj" / "out"

    with jsonout.run("extend") as session:
        extend.extend_clips(
            clips, Padding(1.0, 1.0), out_dir=out, speech=SpeechSettings(enabled=False)
        )

    refused = [w["message"].split(":")[0] for w in session.warnings
               if w["code"] == "clip_after_join_refused"]  # fmt: skip
    assert refused == ["Did not write 002_b.mp4 into the new folder"]
    (entry,) = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert (entry["file"], entry["start"], entry["end"]) == ("001_a.mp4", 9.0, 20.5)


@pytest.mark.parametrize("pattern", ["002_b.mp4", "009_*"])
def test_a_clip_override_of_a_refused_clip_is_no_error(home, tmp_path, monkeypatch, reads, pattern):
    """``--clip-override`` naming only a refused clip skips it (its warning names it); one that
    matches no clip at all still stops the run."""
    clips, _ = _refused_pair(tmp_path, monkeypatch)
    out = tmp_path / "proj" / "out"

    def run() -> None:
        extend.extend_clips(
            clips, Padding(1.0, 1.0), out_dir=out, speech=SpeechSettings(enabled=False),
            clip_overrides={pattern: {"extend_end": 2.0}},
        )  # fmt: skip

    if pattern == "009_*":
        with pytest.raises(ValueError, match="009_\\*: matches no clip in the folder"):
            run()
        return
    run()
    assert [p.name for p in out.glob("*.mp4")] == ["001_a.mp4"]


def test_extend_in_place_leaves_out_a_refused_clip_whose_file_is_missing(
    home, tmp_path, monkeypatch, reads
):
    """In place, a refused clip an interrupted run had finished but whose file is gone is not
    "left as it is" listed with a stale stamp: it is left out with a ``missing_clips`` warning,
    as any missing clip."""
    clips, _ = _refused_pair(tmp_path, monkeypatch, b_file=False)
    write(folders.resume_path(clips) / folders.RESUME_FILE, json.dumps({"clips": ["002_b.mp4"]}))

    with jsonout.run("extend") as session:
        extend.extend_clips(
            clips,
            Padding(1.0, 1.0),
            out_dir=clips,
            force=True,
            speech=SpeechSettings(enabled=False),
        )

    codes = {w["code"]: w["message"] for w in session.warnings}
    assert codes["clip_after_join_refused"].startswith("Did not make 002_b.mp4 again:")
    assert "002_b.mp4" in codes["missing_clips"]
    listed = json.loads((clips / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert [e["file"] for e in listed] == ["001_a.mp4"]
