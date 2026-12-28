"""A browser preview of an analysed recording takes its sound from the recording's sound files
when they can be used (sound step 5, PR A): every track mixed, padded to the preview's range, a
late track delayed by whole samples. Without usable files (not analysed,
``CUTPOINT_SOUND_FILES=0``, made from its timeline copy) the preview's command is the one before,
to the argument.

The recordings are made here (:mod:`_tsmedia`): each track a sine of its own pitch. The proxies
are encoded on the CPU; the sound compared is the one of the same command with PCM instead of
AAC (:func:`_pcm_args`), so it is compared to the sample."""

from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import make_recording
from conftest import media_info, needs_ffmpeg
from cutpoint import audio_tracks, cache, envelope, sound, stage, ui
from cutpoint.ffmpeg_utils import VideoEncoder, find_tool, probe
from cutpoint.ui import media as ui_media

pytestmark = pytest.mark.slow

RATE = 48000
AAC_FRAME_S = 1024 / RATE
FRAME_S = 0.1  # one picture frame of a recording of _tsmedia (10 fps)
NVENC = VideoEncoder("nvenc")  # never run: the encodes are faked or on the CPU


def _pcm_args(args: list[str], out: Path) -> list[str]:
    """``args`` with float PCM sound written to ``out`` (an MKV) instead of AAC to an MP4."""
    pcm = list(args)
    at = pcm.index("aac")
    pcm[at : at + 3] = ["pcm_f32le"]  # no -b:a
    at = pcm.index("-movflags")
    del pcm[at : at + 2]
    pcm[-1] = str(out)
    return pcm


class Encodes:
    """``Media._encode`` faked at the process boundary: records each command; ``fail`` says
    which fail (exit 1, nothing written); with ``real`` each other one runs on ffmpeg, once as
    it is and once with PCM sound beside its output (:func:`_pcm_args`)."""

    def __init__(self, real: bool = False, fail=lambda args, n: False) -> None:
        self.calls: list[list[str]] = []
        self.real, self.fail = real, fail

    def __call__(self, args, window=None, progress=None) -> tuple[int, str]:
        self.calls.append(list(args))
        if self.fail(args, len(self.calls)):
            return 1, "failed"
        out = Path(args[-1])
        if not self.real:
            out.write_bytes(b"proxy")
            return 0, ""
        cmd = [find_tool("ffmpeg"), *args[1:]]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        pcm = _pcm_args(cmd, out.with_name(f"{out.name}.pcm.mkv"))
        subprocess.run(pcm, check=True, capture_output=True, timeout=120)
        return 0, ""


def _media(monkeypatch, encodes: Encodes, gpu: VideoEncoder | None = None) -> ui.Media:
    media = ui.Media()
    monkeypatch.setattr(media, "_encode", encodes)
    monkeypatch.setattr(media, "_gpu_encoder", lambda: gpu)
    return media


def _whole(media: ui.Media, project: Path, src: Path) -> None:
    info = probe(src)
    proxy = project / "ui" / "proxy" / "k.mp4"
    media._build(project, src, proxy, "k", info.audio_streams, "", info.duration)


def _window(media: ui.Media, project: Path, src: Path, lo: float, hi: float) -> None:
    n = probe(src).audio_streams
    win = ui_media.ProxyWindow(project, src, "k", round(lo * 100), round(hi * 100), n, "")
    media._build_window(win)


def _wavs(args: list[str]) -> list[str]:
    return [a for a in args if a.endswith(".wav")]


def _files(src: Path) -> sound.Clocked:
    assert sound.ensure(src) is not None
    clocked = sound.usable(src)
    assert clocked is not None
    return clocked


def _decoded(out: Path) -> np.ndarray:
    """The sound of the PCM twin of the proxy ``out``: float ``(samples, 2)`` at 48 kHz."""
    made = out.with_name(f"{out.name}.pcm.mkv")
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(made), "-map", "0:a:0", "-f", "f32le"]
    raw = subprocess.run([*args, "-"], check=True, capture_output=True, timeout=120).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


def _want(clocked: sound.Clocked, tracks: int, lo: float, hi: float) -> np.ndarray:
    """The files' samples of every track from ``lo`` to ``hi``, each placed and summed."""
    want = np.zeros((round((hi - lo) * RATE), 2), np.float32)
    for i in range(tracks):
        s = sound.span(clocked, i, lo, hi)
        if s is None:
            continue
        with s.file.open("rb") as f:
            f.seek(sound._HEADER + 8 * s.first)
            got = np.fromfile(f, "<f4", 2 * (s.end - s.first)).reshape(-1, 2)
        want[s.lead : s.length] += got
    return want


@needs_ffmpeg
@pytest.mark.parametrize("window", [None, (5.0, 7.0)], ids=["whole", "window"])
def test_without_usable_files_the_proxy_command_is_the_one_before(tmp_path, monkeypatch, window):
    """Not analysed (and no sound files made by the preview), ``CUTPOINT_SOUND_FILES=0``: the
    command before, to the argument; with the files, their WAVs are read."""
    src = make_recording(tmp_path / "a.ts", 12, [(0.0, None), (0.5, None)], rate=RATE, codec="aac")
    project = tmp_path / "p"
    project.mkdir()

    def build() -> list[str]:
        encodes = Encodes()
        media = _media(monkeypatch, encodes)
        if window is None:
            _whole(media, project, src)
        else:
            _window(media, project, src, *window)
        [args] = encodes.calls
        return args

    before = build()
    assert sound.usable(src) is None
    assert not (cache.source_folder(src) / sound.FOLDER).exists()  # a preview makes none
    _files(src)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    assert build() == before
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    after = build()
    assert len(_wavs(after)) == 2
    assert not _wavs(before)


@needs_ffmpeg
@pytest.mark.parametrize("case", ["timeline copy", "re-muxed"])
def test_files_made_from_the_timeline_copy_are_not_read(tmp_path, monkeypatch, caplog, case):
    """Files made from another file than the one the preview reads (here the timeline copy, with
    no copy registered) are not used (one DEBUG line), the command is the one before. The same
    when the recording has another number of tracks than the cached lookup said (re-muxed
    since): no track index past its own."""
    src = make_recording(tmp_path / "a.ts", 12, [(0.0, None), (0.5, None)], rate=RATE, codec="aac")
    project = tmp_path / "p"
    project.mkdir()
    clocked = _files(src)
    n = probe(src).audio_streams
    if case == "timeline copy":
        copy = dataclasses.replace(clocked.files, read={**clocked.files.read, "timeline": True})
        monkeypatch.setattr(
            sound, "for_clips", lambda *_a, **_k: sound.Clocked(copy, clocked.shift)
        )
        told = "timeline copy"
    else:
        n, told = n + 1, f"has {n} audio tracks, not {n + 1}"
    encodes = Encodes()
    media = _media(monkeypatch, encodes)
    proxy = project / "ui" / "proxy" / "k.mp4"
    with caplog.at_level(logging.DEBUG, logger="cutpoint"):
        media._build(project, src, proxy, "k", n, "", probe(src).duration)
    assert encodes.calls == [ui_media.proxy_args(src, project / "ui" / "proxy" / "k.part.mp4", n)]
    assert [r.levelno for r in caplog.records if told in r.getMessage()] == [logging.DEBUG]


@needs_ffmpeg
@pytest.mark.parametrize("files_of", ["copy", "recording"])
def test_with_a_copy_read_only_files_made_from_it_are_used(tmp_path, monkeypatch, caplog, files_of):
    """With a timeline copy registered the preview reads the copy: files made from the copy are
    used (a join moved the sound after it), files made from the recording are not (one DEBUG
    line), whatever their clocks."""
    src = make_recording(tmp_path / "a.ts", 12, [(0.0, None), (0.5, None)], rate=RATE, codec="aac")
    project = tmp_path / "p"
    project.mkdir()
    clocked = _files(src)
    n = probe(src).audio_streams
    copy = tmp_path / "timeline.ts"
    shutil.copy(src, copy)
    monkeypatch.setattr(stage, "timeline_copy", lambda p: str(copy) if p == str(src) else None)
    made = {**clocked.files.read, "timeline": files_of == "copy"}
    files = dataclasses.replace(clocked.files, read=made)
    monkeypatch.setattr(sound, "for_clips", lambda *_a, **_k: sound.Clocked(files, clocked.shift))
    encodes = Encodes()
    media = _media(monkeypatch, encodes)
    proxy = project / "ui" / "proxy" / "k.mp4"
    with caplog.at_level(logging.DEBUG, logger="cutpoint"):
        media._build(project, src, proxy, "k", n, "", probe(src).duration)
    [args] = encodes.calls
    assert args[args.index("-i") + 1] == str(copy)
    told = [r.levelno for r in caplog.records if "are of the recording" in r.getMessage()]
    if files_of == "copy":
        assert len(_wavs(args)) == n and not told
    else:
        assert args == ui_media.proxy_args(src, project / "ui" / "proxy" / "k.part.mp4", n)
        assert told == [logging.DEBUG]


@pytest.mark.parametrize("kind", ["whole", "window"])
def test_a_build_started_after_the_copy_changed_is_not_stored(tmp_path, monkeypatch, kind):
    """A proxy is named when asked for, but reads the file chosen when its encode starts: one
    that starts after a timeline copy was registered (asked for without) encodes nothing and
    stores nothing under the name of the other read, so the next request names it anew."""
    src = tmp_path / "a.ts"
    src.write_bytes(b"x")
    project = tmp_path / "p"
    project.mkdir()
    monkeypatch.setattr(stage, "timeline_copy", lambda p: str(tmp_path / "timeline.ts"))
    encodes = Encodes()
    media = _media(monkeypatch, encodes)
    folder = project / "ui" / "proxy"
    if kind == "whole":
        media._build(project, src, folder / "k.mp4", "k", 1, "", 3.0, False)
        assert media.proxies[project, "k"] == "failed"
    else:
        media._build_window(ui_media.ProxyWindow(project, src, "k", 0, 300, 1, "", False))
    assert not encodes.calls
    assert not list(folder.glob("*.mp4"))


@pytest.mark.parametrize("kind", ["whole", "window"])
def test_a_key_marked_for_a_copy_it_was_not_named_for_is_probed_again(tmp_path, monkeypatch, kind):
    """A key is named without a timeline copy but its probe read one (the copy was registered
    between the two, then gone): its mark says the copy, the copy is none, so the build is
    refused; the refusal forgets the probe, and the next request probes it again and builds,
    instead of being refused for good."""
    src = tmp_path / "a.ts"
    src.write_bytes(b"x")
    project = tmp_path / "p"
    project.mkdir()
    monkeypatch.setattr(stage, "timeline_copy", lambda p: None)
    monkeypatch.setattr(ui_media, "_no_picture", lambda _f: False)
    encodes = Encodes()
    media = _media(monkeypatch, encodes)
    probes: list[str] = []

    def probe_again(_real, key):
        probes.append(key)
        media.probed[key] = (False, 3.0, 1, "")
        return True

    monkeypatch.setattr(media, "_probe", probe_again)
    content = media.key(src)
    assert content is not None
    media.probed[content] = (False, 3.0, 1, "")
    media.copy_reads.add(content)  # what the probe did when the copy was registered
    folder = project / "ui" / "proxy"
    window = (0.0, 3.0) if kind == "window" else None
    # the builds check the copy once prepare has returned: its own status call would otherwise
    # probe again a key a fast build has just forgotten (a later request, not this one)
    returned = threading.Event()
    changed = ui_media._copy_changed

    def copy_changed(real, copy):
        assert returned.wait(10)
        return changed(real, copy)

    monkeypatch.setattr(ui_media, "_copy_changed", copy_changed)

    def request() -> None:
        # through prepare: it passes the copy flag and the content key on to the build
        returned.clear()
        media.prepare(project, str(src), window)
        returned.set()
        media.pool.submit(lambda: None).result(10)
        _wait_until(lambda: lane_idle(media))

    try:
        request()
        assert not encodes.calls and not list(folder.glob("*.mp4"))
        assert content not in media.probed and content not in media.copy_reads
        request()
    finally:
        media.shutdown()
    assert probes == [content]
    assert len(encodes.calls) == (2 if window else 1) and list(folder.glob("*.mp4"))


def _wait_until(done) -> None:
    end = time.monotonic() + 10
    while not done() and time.monotonic() < end:
        time.sleep(0.01)
    assert done()


def lane_idle(media: ui.Media) -> bool:
    with media.lock:
        return not media.window_lane.queue and media.window_lane.running is None


@needs_ffmpeg
@pytest.mark.parametrize("named_with_copy", [False, True], ids=["named-plain", "named-copy"])
def test_a_probe_that_read_another_file_than_its_key_names_is_not_kept(
    tmp_path, monkeypatch, named_with_copy
):
    """A key is named for "no copy" (or "copy") at stat time but its probe finds the copy
    registered (or removed): its result and marks would not fit its name and be served again
    whenever the copy state returns to it. Nothing is cached then, the page asks again, and
    with the state stable the next request probes and builds under the name of what it reads."""
    src = make_recording(tmp_path / "a.ts", 2, [(0.0, None)], rate=RATE, codec="aac")
    copy = tmp_path / "timeline.ts"
    shutil.copy(src, copy)
    project = tmp_path / "p"
    project.mkdir()
    state = {"copy": named_with_copy}
    monkeypatch.setattr(stage, "timeline_copy", lambda p: str(copy) if state["copy"] else None)
    media = _media(monkeypatch, Encodes())
    content = media.key(src)
    assert content is not None
    state["copy"] = not named_with_copy  # changes between the stat and the probe
    try:
        assert media.info(src, content) is None
        assert content not in media.probed and content not in media.copy_reads
        assert content not in media.still_color
        now = media.key(src)
        assert now is not None and now != content
        assert media.info(src, now) is not None
        assert (now in media.copy_reads) == (not named_with_copy)
        media.prepare(project, str(src))
        media.pool.submit(lambda: None).result(30)
    finally:
        media.shutdown()
    assert (project / "ui" / "proxy" / f"{media._proxy_key(now)}.mp4").is_file()
    assert media.status(project, str(src))[0] == "ready"


def test_a_forget_leaves_a_key_that_is_being_probed_alone():
    """A refused build forgets its own key; a key a request thread is probing right then keeps
    its marks and the stills' colour filter (its probe is newer than the refusal)."""
    media = ui.Media()
    media.probed["k"] = (False, 3.0, 1, "")
    media.copy_reads.add("k")
    media.still_color["k"] = "f"
    media.probing["k"] = threading.Event()
    media._forget("k")
    assert "k" in media.probed and "k" in media.copy_reads and "k" in media.still_color
    del media.probing["k"]
    media._forget("k")
    assert "k" not in media.probed and "k" not in media.copy_reads
    assert "k" not in media.still_color


def test_info_survives_a_forget_between_its_check_and_its_read():
    """A forget landing right after the check of ``info`` is no KeyError (a 500 for the
    request)."""

    class Forgotten(dict):
        def __contains__(self, key):
            had = super().__contains__(key)
            self.pop(key, None)  # the forget lands after the check
            return had

    media = ui.Media()
    media.probed = Forgotten({"k": (False, 3.0, 1, "")})
    assert media.info(Path("a.ts"), "k") == (False, 3.0, 1, "")


def _stubbed_probe(monkeypatch, src: Path, named: bool, read: bool) -> dict[str, bool]:
    """ffprobe faked at the process boundary (a source that plays as is); ``named``: a timeline
    copy is registered when a key is named, ``read``: the probe read it. Both can be changed."""
    state = {"named": named, "read": read}
    monkeypatch.setattr(ui_media, "probe", lambda p: media_info(Path(p), duration=10.0))
    monkeypatch.setattr(ui_media, "timeline_read", lambda _i: state["read"])
    monkeypatch.setattr(stage, "timeline_copy", lambda p: "copy.ts" if state["named"] else None)
    return state


@pytest.mark.parametrize(
    ("named", "read", "touch", "kept"),
    [(False, False, True, True), (False, True, False, False), (True, False, False, False)],
    ids=["mtime-changed", "copy-appeared", "copy-gone"],
)
def test_a_probe_is_refused_only_when_the_copy_state_alone_disagrees_with_its_key(
    tmp_path, monkeypatch, named, read, touch, kept
):
    """A source with no copy whose file changes between its key and its probe (still being
    copied or recorded, or a key kept for a moment) is served as before; only a probe that read
    the copy otherwise than the key names is not kept."""
    src = tmp_path / "a.mp4"
    src.write_bytes(b"x" * 100)
    _stubbed_probe(monkeypatch, src, named, read)
    media = ui.Media()
    key = media.key(src)
    assert key is not None
    if touch:
        os.utime(src, ns=(1_000_000_000, 1_000_000_000))
    assert (media.info(src, key) is not None) is kept
    assert (key in media.probed) is kept


def test_a_probe_that_was_not_kept_is_asked_again_not_failed(tmp_path, monkeypatch):
    """The status of a key whose probe was not kept is "preparing" (the routes answer 409, the
    page asks again), never "failed"; the next request probes again and answers as usual."""
    src = tmp_path / "a.mp4"
    src.write_bytes(b"x" * 100)
    project = tmp_path / "p"
    project.mkdir()
    state = _stubbed_probe(monkeypatch, src, False, True)
    media = ui.Media()
    key = media.key(src)
    assert media.status(project, str(src), key) == ("preparing", None)
    assert key not in media.probed
    state["read"] = False  # the copy state is stable again
    assert media.status(project, str(src), key)[0] == "ready"
    assert key in media.probed


def test_the_envelope_of_a_probe_that_was_not_kept_is_pending(tmp_path, monkeypatch):
    """The envelope of a key whose probe was not kept answers pending (the page asks again)."""
    src = tmp_path / "a.mp4"
    src.write_bytes(b"x" * 100)
    project = tmp_path / "p"
    project.mkdir()
    _stubbed_probe(monkeypatch, src, False, True)
    media = ui.Media()
    key = media.key(src)
    assert media.envelope(project, str(src)) == {"pending": True}
    assert key not in media.probed


@needs_ffmpeg
def test_a_track_whose_file_names_no_speakers_keeps_the_preview_as_before(
    tmp_path, monkeypatch, caplog
):
    """Every track of a preview is read from the files, also one the export leaves out: a
    second track of more than two channels whose file names no speakers (mask 0, written here
    as in tests/test_export_sound_files.py) sends the preview back to the command before, with
    one INFO line."""
    src = make_recording(
        tmp_path / "a.mkv", 12, [(0.0, None), (0.0, None)], channels=6, rate=RATE, codec="aac"
    )
    track = _files(src).files.tracks[1]
    assert track.channels == 6 and track.file is not None
    with track.file.open("r+b") as f:  # same size: the files stay usable
        f.seek(sound._MASK_AT)
        f.write(struct.pack("<I", 0))
    assert sound.channel_mask(track) == 0
    project = tmp_path / "p"
    project.mkdir()
    encodes = Encodes()
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        _whole(_media(monkeypatch, encodes), project, src)
    tmp = project / "ui" / "proxy" / "k.part.mp4"
    assert encodes.calls == [ui_media.proxy_args(src, tmp, 2)]
    assert [r.getMessage() for r in caplog.records if "sound files" in r.getMessage()] == [
        "a.mkv: its sound files cannot be used (the file of audio track 2 names no speakers "
        "for its channels); its sound is read from the recording"
    ]


def _span(track: int, lead: int = 0, end: int = 2 * RATE) -> sound.Span:
    return sound.Span(track, Path(f"t{track}.wav"), RATE, 1000, 1000 + end, lead)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv", "ts"])
def test_proxy_args_with_spans_read_the_wavs_after_the_picture(tmp_path, ext):
    """The WAVs are inputs 1 and on; each track padded to the range, a late one delayed, several
    summed; the picture of a TS window keeps its ``-copyts`` placement; an empty span list: no
    audio, as of a source without any."""
    src = make_recording(
        tmp_path / f"a.{ext}", 12, [(0.0, None), (0.0, None)], rate=RATE, codec="aac"
    )
    out = tmp_path / "w.mp4"
    spans = [_span(0, end=RATE), _span(1, lead=RATE // 2, end=RATE)]

    args = ui_media.proxy_args(src, out, 2, lo=5.0, hi=7.0, sound=spans, duration=2.0)

    inputs = [args[i + 1] for i, a in enumerate(args) if a == "-i"]
    assert inputs == [str(src), "t0.wav", "t1.wav"]
    graph = args[args.index("-filter_complex") + 1]
    assert graph.count(f"apad=whole_len={2 * RATE}") == 2
    assert f"adelay={RATE // 2}S" in graph
    assert "amix=inputs=2:" in graph
    assert args[args.index("-map", args.index("-map") + 1) + 1] == "[a]"
    assert "0:a:0?" not in args
    assert "[0:a" not in graph  # none of the recording's own tracks (clocked_mix, mix_head)
    assert ("-copyts" in args) == (ext == "ts")
    output = args[args.index("-vf") :]  # the output's options, after the WAVs' own -t
    assert output[output.index("-t") + 1] == "2.000"

    silent = ui_media.proxy_args(src, out, 2, lo=5.0, hi=7.0, sound=[], duration=2.0)
    assert [a for a in silent if a == "-map"] == ["-map"]  # the picture only
    assert "-filter_complex" not in silent
    assert not _wavs(silent)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "tracks", "window"),
    [
        ("mp4", [(0.0, None)], None),
        ("ts", [(0.0, None), (6.5, None)], (5.0, 7.0)),
        ("mkv", [(0.0, None), (0.3, 4.0)], None),
    ],
    ids=["mp4 whole", "ts window, late track", "mkv whole, a track ends"],
)
def test_the_proxy_sound_is_the_samples_of_the_files(tmp_path, monkeypatch, ext, tracks, window):
    """Every track's samples, a late one delayed by whole samples, one that ends padded, summed:
    to the sample, also beside a TS picture read with ``-copyts``; the AAC proxy's sound is as
    long as its picture."""
    src = make_recording(tmp_path / f"a.{ext}", 12, tracks, channels=2, rate=RATE, codec="aac")
    clocked = _files(src)
    project = tmp_path / "p"
    project.mkdir()
    encodes = Encodes(real=True)
    media = _media(monkeypatch, encodes)

    if window is None:
        _whole(media, project, src)
        lo, hi = 0.0, probe(src).duration
    else:
        _window(media, project, src, *window)
        lo, hi = window

    [args] = encodes.calls
    assert len(_wavs(args)) == len(tracks)
    [out] = [f for f in (project / "ui" / "proxy").glob("*.mp4") if ".part" not in f.name]
    pcm = _decoded(Path(args[-1]))
    want = _want(clocked, len(tracks), lo, hi)
    assert len(pcm) == len(want)
    np.testing.assert_array_equal(pcm, want)
    made = probe(out)
    assert made.audio_streams == 1
    # the range: the container's length, which the source's AAC may take 21 ms past its picture
    assert made.audio_duration == pytest.approx(hi - lo, abs=AAC_FRAME_S)
    assert made.vduration == pytest.approx(made.audio_duration, abs=FRAME_S)


WINDOW = (5.0, 7.0)


def _lane(media: ui.Media, project: Path, src: Path, lane: str) -> tuple[Path, dict]:
    """Build the whole proxy or the window :data:`WINDOW` of ``src``: its temporary file and the
    range arguments of :func:`~cutpoint.ui.media.proxy_args` for it."""
    if lane == "whole":
        _whole(media, project, src)
        return project / "ui" / "proxy" / "k.part.mp4", {}
    _window(media, project, src, *WINDOW)
    lo, hi = WINDOW
    name = f"k.w{round(lo * 100)}-{round(hi * 100)}.part.mp4"
    return project / "ui" / "proxy" / name, {"lo": lo, "hi": hi}


@needs_ffmpeg
@pytest.mark.parametrize("lane", ["whole", "window"])
def test_the_libx264_retry_reads_the_same_sound(tmp_path, monkeypatch, lane):
    """The sound is decided once per build: a failed GPU encode is redone on the CPU with the
    same WAVs and graph, though the files are switched off between the two."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None), (0.5, None)], rate=RATE, codec="aac")
    _files(src)
    project = tmp_path / "p"
    project.mkdir()

    def gpu_fails(_args, n) -> bool:
        if n == 1:  # anything decided from now on would read the recording
            monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
        return n == 1

    encodes = Encodes(fail=gpu_fails)

    _lane(_media(monkeypatch, encodes, NVENC), project, src, lane)

    first, retry = encodes.calls
    assert [a[a.index("-c:v") + 1] for a in encodes.calls] == ["h264_nvenc", "libx264"]
    assert _wavs(first) == _wavs(retry) != []
    graph = first[first.index("-filter_complex") + 1]
    assert retry[retry.index("-filter_complex") + 1] == graph


@needs_ffmpeg
@pytest.mark.parametrize("lane", ["whole", "window"])
def test_sound_files_removed_before_the_run_are_not_a_failure(tmp_path, monkeypatch, caplog, lane):
    """The cache limit removes sound files first: removed between the decision and ffmpeg's
    read, the proxy is built again with the recording's sound (one INFO line), with the same
    encoder: the libx264 retry is not used up."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None)], rate=RATE, codec="aac")
    clocked = _files(src)
    project = tmp_path / "p"
    project.mkdir()

    def removed(args, _n) -> bool:
        if not _wavs(args):
            return False
        for t in clocked.files.tracks:
            if t.file is not None:
                t.file.unlink(missing_ok=True)
        return True

    encodes = Encodes(fail=removed)
    media = _media(monkeypatch, encodes, NVENC)
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        tmp, window = _lane(media, project, src, lane)

    told = [r for r in caplog.records if "sound files" in r.getMessage()]
    assert [r.levelno for r in told] == [logging.INFO]
    info = probe(src)
    fallback = ui_media.proxy_args(src, tmp, info.audio_streams, encoder=NVENC, **window)
    assert len(encodes.calls) == 2
    assert _wavs(encodes.calls[0])
    assert encodes.calls[1] == fallback
    assert tmp.with_name(tmp.name.replace(".part", "")).is_file()
    assert not media.gpu_failed


@needs_ffmpeg
def test_the_proxy_key_is_the_same_with_and_without_files(tmp_path):
    """Previews made before the files keep their name: nothing is remade because they appear."""
    src = make_recording(tmp_path / "a.ts", 12, [(0.0, None), (0.5, None)], rate=RATE, codec="aac")

    def key() -> str | None:
        media = ui.Media()
        return media._proxy_key(media._lookup(src)[0])

    before = key()
    _files(src)
    assert key() == before is not None


def _record(src: Path, streams: int, analysis: list[int] | None) -> None:
    """The analysis's record of ``src``'s tracks (``analysis``: the tracks it mixes)."""
    record = {"version": audio_tracks.TRACKS_CACHE_VERSION, "streams": streams, "tracks": [0, 1]}
    if analysis is not None:
        record["analysis"] = analysis
    cache.save_json(cache.source_dir(src) / audio_tracks.TRACKS_CACHE, record)


@needs_ffmpeg
@pytest.mark.parametrize("kept", [[0, 1], [0, 2]], ids=["last is the copy", "middle is the copy"])
def test_a_track_the_analysis_left_out_as_a_copy_is_not_in_the_preview(tmp_path, monkeypatch, kept):
    """A copied track played twice in the preview (every track was mixed); now the tracks of the
    analysis are, and the preview keeps its name, so one made before is still used."""
    src = make_recording(
        tmp_path / "a.mkv", 12, [(0.0, None)] * 3, channels=2, rate=RATE, codec="aac"
    )
    files = [t.file for t in _files(src).files.tracks]
    project = tmp_path / "p"
    project.mkdir()
    key = ui.Media()._proxy_key(ui.Media()._lookup(src)[0])

    def mixed(analysis: list[int] | None) -> list[str]:
        _record(src, 3, analysis)
        encodes = Encodes()
        _whole(_media(monkeypatch, encodes), project, src)
        return _wavs(encodes.calls[0])

    assert len(mixed(None)) == 3  # not analysed: every track
    assert len(mixed([0, 1, 2])) == 3  # analysed without copies: as before
    assert {Path(w) for w in mixed(kept)} == {files[i] for i in kept}  # the copy's file is not
    assert ui.Media()._proxy_key(ui.Media()._lookup(src)[0]) == key


@needs_ffmpeg
@pytest.mark.parametrize(
    "kept", [[0, 1], [0, 2], [1]], ids=["last is the copy", "middle is the copy", "one of three"]
)
def test_read_from_the_recording_the_preview_leaves_the_copy_out_too(tmp_path, monkeypatch, kept):
    """The sound files off (or gone): the command that reads the recording mixes the tracks of
    the analysis, and the one track left of a recording is mapped, not mixed; it runs."""
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    src = make_recording(
        tmp_path / "a.mkv", 12, [(0.0, None)] * 3, channels=2, rate=RATE, codec="aac"
    )
    _record(src, 3, kept)
    project = tmp_path / "p"
    project.mkdir()
    encodes = Encodes(real=True)
    _whole(_media(monkeypatch, encodes), project, src)
    [args] = encodes.calls
    text = " ".join(args)
    assert not _wavs(args)
    if len(kept) > 1:
        assert [f"[0:a:{i}]" in text for i in range(3)] == [i in kept for i in range(3)]
        assert f"amix=inputs={len(kept)}:" in text
    else:
        assert "amix" not in text and "-filter_complex" not in args
        assert "0:a:1?" in args
    [out] = [f for f in (project / "ui" / "proxy").glob("*.mp4") if ".part" not in f.name]
    assert probe(out).audio_streams == 1


_GRAPH = (
    "[0:a:0]aresample=async=1:min_hard_comp=0.02:first_pts=0,apad=pad_len=1[ck0_0];"
    "[0:a:1]aresample=async=1:min_hard_comp=0.02:first_pts=0[ck0_1];"
    "[0:a:2]aresample=async=1:min_hard_comp=0.02:first_pts=0[ck0_2];"
    "[ck0_0][ck0_1][ck0_2]amix=inputs=3:normalize=0:duration=longest,"
    "asetnsamples=n=1024:p=0,asetpts=N/SR/TB,aselect='gt(n+samples_n,1)'[a]"
)
_PLACE = "asetpts=PTS-({clock})/TB,atrim=0:2.000,"  # ``{clock}``: filled by the test
_RESAMPLE = "aresample=async=1:min_hard_comp=0.02:first_pts=0"
_TS_GRAPH = (
    f"[0:a:0]{_PLACE}{_RESAMPLE},apad=pad_len=1[ck0_0];"
    f"[0:a:1]{_PLACE}{_RESAMPLE}[ck0_1];"
    f"[0:a:2]{_PLACE}{_RESAMPLE}[ck0_2];" + _GRAPH.split(";")[3]
)
_TAIL = [
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p",
]  # fmt: skip
_END = [
    "-g", "30", "-fpsmax", "30", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "OUT.mp4",
]  # fmt: skip
_SCALE = "scale=-2:min(720\\,ih)"


@needs_ffmpeg
@pytest.mark.parametrize("record", ["none", "unreadable", "stale"])
def test_without_a_usable_record_the_preview_and_waveform_commands_are_the_ones_before(
    tmp_path, record
):
    """Never analysed, an unreadable record, one of another recording: the arguments are those of
    origin/main (taken from running its ``proxy_args`` and ``ffmpeg_args`` on these files; the TS
    window without ``-ss 0.000`` since #2230), for the plain read, the TS window and the clocked
    mix of the waveform; so is one track."""
    ts = make_recording(tmp_path / "a.ts", 12, [(0.0, None)] * 3, rate=16000)
    mkv = make_recording(tmp_path / "a.mkv", 12, [(0.0, None)] * 3, rate=16000)
    one = make_recording(tmp_path / "o.mkv", 12, [(0.0, None)], rate=16000)
    for src in (ts, mkv):
        folder = cache.source_dir(src)
        file = folder / audio_tracks.TRACKS_CACHE
        if record == "unreadable":
            file.write_text("{not json")
        elif record == "stale":  # a record of a recording of two tracks, with a copy
            _record(src, 2, [0])
    out = Path("OUT.mp4")
    pre = ["ffmpeg", "-y", "-nostdin", "-v", "error"]

    def head(path: Path, graph: list[str], *, vf: str = _SCALE, window=()) -> list[str]:
        return [*pre, *window, "-i", str(path), "-map", "0:V:0", *graph, "-vf", vf]

    mix = ["-filter_complex", _GRAPH, "-map", "[a]"]
    assert ui_media.proxy_args(mkv, out, 3) == [*head(mkv, mix), *_TAIL, *_END]
    one_args = head(one, ["-map", "0:a:0?"])
    assert ui_media.proxy_args(one, out, 1) == [*one_args, *_TAIL, *_END]
    # the one value the muxer decides: the recording's start time, read as the product reads it
    info = probe(ts)
    assert info.fstart > 0
    clock = f"{info.fstart + 5.0:.6f}"
    trim = f"{info.fstart + 5.0 - 0.5 / float(info.fps):.6f}"
    ts_vf = f"trim=start={trim},setpts='max(0,PTS-({clock})/TB)'," + _SCALE
    ts_mix = ["-filter_complex", _TS_GRAPH.replace("{clock}", clock), "-map", "[a]"]
    want_ts = [
        *head(ts, ts_mix, vf=ts_vf, window=["-copyts"]),
        *_TAIL,
        "-t",
        "2.000",
        *_END,
    ]
    assert ui_media.proxy_args(ts, out, 3, lo=5.0, hi=7.0) == want_ts
    mkv_win = [*head(mkv, mix, window=["-ss", "5.000"]), *_TAIL, "-t", "2.000", *_END]
    assert ui_media.proxy_args(mkv, out, 3, lo=5.0, hi=7.0) == mkv_win

    env_graph = _GRAPH.replace("first_pts=0", "first_pts=0:rematrix_maxval=1")
    env_mix = ["-filter_complex", env_graph, "-map", "[a]", "-ac", "1", "-ar", "8000"]
    env_base = ["ffmpeg", "-v", "error", "-nostdin", "-i", "S", "-vn"]
    assert envelope.ffmpeg_args("S", 3) == [*env_base, *env_mix, "-f", "s16le", "pipe:1"]
    ts_tail = ["-map", "0:V:0?", "-c:v", "copy", "-f", "null", "-"]
    want_env_ts = [*env_base, *env_mix, "-f", "s16le", "pipe:1", *ts_tail]
    assert envelope.ffmpeg_args("S", 3, video=True) == want_env_ts
    one_env = [*env_base, "-af", "aresample=async=1:min_hard_comp=0.02:first_pts=0"]
    assert envelope.ffmpeg_args("S", 1) == [
        *one_env,
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "pipe:1",
    ]


# ---------------------------------------------------- a recording with packets that did not decode
DAMAGE = "noise=amount='if(between(pts*tb\\,8\\,10)\\,2\\,0)'"  # every 2nd byte of 8-10 s


def _ffmpeg(*args: str) -> None:
    cmd = [find_tool("ffmpeg"), "-v", "error", "-y", *args]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)


def _damaged(tmp_path: Path, kind: str) -> Path:
    """A 12 s recording whose sound files are made, in the kind that ``sound.for_clips`` takes
    (``listed``: a few packets failed; ``left out``: of two tracks none of the second decodes)
    or refuses (``unlisted``: more failed than the record lists; ``changed``: its sound changes
    channels)."""
    if kind == "changed":  # MPEG-TS segments joined as they are: stereo, mono, stereo
        parts = []
        for k, (seconds, channels, offset) in enumerate([(4, 2, 0), (2, 1, 4), (6, 2, 6)]):
            part = tmp_path / f"{k}.ts"
            args = ["-f", "lavfi", "-i", f"testsrc2=size=64x48:rate=25:duration={seconds}"]
            args += ["-f", "lavfi", "-i", f"sine=440:d={seconds}", "-c:v", "libx264"]
            args += ["-preset", "ultrafast", "-c:a", "aac", "-ar", str(RATE), "-ac", str(channels)]
            _ffmpeg(*args, "-output_ts_offset", str(offset), "-f", "mpegts", str(part))
            parts.append(part.read_bytes())
        src = tmp_path / "changed.ts"
        src.write_bytes(b"".join(parts))
        return src
    tracks = 2 if kind == "left out" else 1
    args = ["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=25:duration=12"]
    tone = "0.1*sin(2*PI*440*t)|0.1*sin(2*PI*440*t)"  # stereo: a mono track kept a frame
    args += ["-f", "lavfi", "-i", f"aevalsrc='{tone}':s={RATE}:d=12", "-map", "0:v"]
    for _ in range(tracks):
        args += ["-map", "1:a"]
    base = tmp_path / "base.mkv"
    _ffmpeg(*args, "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(base))
    src = tmp_path / "damaged.mkv"
    which = "-bsf:a:1" if kind == "left out" else "-bsf:a:0"
    bsf = "noise=amount=2" if kind == "left out" else DAMAGE
    _ffmpeg("-i", str(base), "-map", "0", "-c", "copy", which, bsf, str(src))
    return src


def _prepared(tmp_path: Path, monkeypatch, kind: str) -> Path:
    if kind == "unlisted":
        monkeypatch.setattr(sound, "LISTED", 1)  # the record lists one of the failed packets
    src = _damaged(tmp_path, "listed" if kind == "unlisted" else kind)
    assert sound.ensure(src) is not None
    assert sound.usable(src) is None  # the analysis reads it with ffmpeg
    assert (sound.for_clips(src) is None) == (kind in ("unlisted", "changed"))
    return src


@needs_ffmpeg
@pytest.mark.parametrize("window", [None, (6.0, 10.0)], ids=["whole", "window"])
@pytest.mark.parametrize("kind", ["listed", "left out", "unlisted", "changed"])
def test_a_preview_reads_the_sound_files_as_a_clips_export_does(
    tmp_path, monkeypatch, kind, window
):
    """Packets that did not decode (as far as the record lists them): the files hold silence of
    their length there, and a preview reads them as the export does; a track of which none
    decodes is left out, the other one is mixed. More failed than the record lists, or a sound
    that changed channels: ffmpeg's command before, to the argument."""
    src = _prepared(tmp_path, monkeypatch, kind)
    project = tmp_path / "p"
    project.mkdir()
    n = probe(src).audio_streams
    encodes = Encodes()
    media = _media(monkeypatch, encodes)
    if window is None:
        _whole(media, project, src)
        before = ui_media.proxy_args(src, project / "ui" / "proxy" / "k.part.mp4", n)
    else:
        _window(media, project, src, *window)
        name = "k.w600-1000.part.mp4"
        before = ui_media.proxy_args(
            src, project / "ui" / "proxy" / name, n, lo=window[0], hi=window[1]
        )
    [args] = encodes.calls
    if kind in ("unlisted", "changed"):
        assert args == before
    else:
        files = sound.for_clips(src).files.tracks
        # the track the export mixes: a track of which none decodes has no file
        assert [Path(w) for w in _wavs(args)] == [files[0].file]
        assert (kind == "listed") == (len(files) == 1)


@needs_ffmpeg
def test_a_preview_of_a_recording_with_failed_packets_has_a_name_of_its_own(tmp_path, monkeypatch):
    """The preview made before read the recording's own sound and has the key of a recording
    without sound files; now it reads the files, so its key differs (one remade once), while
    that of a recording whose files were usable already is the same as before."""
    src = _damaged(tmp_path, "listed")
    good = make_recording(tmp_path / "good.ts", 12, [(0.0, None)], rate=RATE, codec="aac")

    def keys() -> tuple[str | None, str | None]:
        media = ui.Media()
        return tuple(media._proxy_key(media._lookup(p)[0]) for p in (src, good))  # type: ignore

    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    before = keys()  # the names a build without the change gives: no files are looked at
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    assert keys() == before  # not analysed: nothing to read yet
    for p in (src, good):
        assert sound.ensure(p) is not None
    assert sound.usable(src) is None and sound.usable(good) is not None
    after = keys()
    assert after[0] != before[0] and after[0] is not None
    assert after[1] == before[1] is not None


LATE_S = 0.66  # how much later than the sound the video of _late_video starts
FLASH_S = 2.0  # the white frame, in the video's own time (frame 50 at 25 fps)


def _late_video(tmp_path: Path, late: float, suffix: str = ".mpg") -> Path:
    """A 6 s MPEG-PS (MPEG-2, MP2; another container with ``suffix``) whose video stream starts
    ``late`` s after its sound (the sound that much after the video when negative), its first
    stream at 0.5 s as the MPEG-PS muxer puts it; frame 50 is white, the others black, and the
    sound clicks at that frame. Stream copies keep the offset: an encode lines the streams up."""
    video, audio, src = tmp_path / "v.mkv", tmp_path / "a.mka", tmp_path / f"late{suffix}"
    frames = "color=black:size=160x120:rate=25:duration=6,"
    frames += "geq=lum='if(eq(N,50),235,16)':cb=128:cr=128"
    _ffmpeg("-f", "lavfi", "-i", frames, "-c:v", "mpeg2video", "-g", "12", str(video))
    at = FLASH_S + late
    click = f"aevalsrc='if(between(t,{at},{at + 0.005}),0.8,0)':s={RATE}:d=7"
    _ffmpeg("-f", "lavfi", "-i", click, "-ac", "2", "-c:a", "mp2", "-b:a", "192k", str(audio))
    inputs = ["-itsoffset", f"{abs(late)}", "-i", str(video if late > 0 else audio)]
    inputs += ["-i", str(audio if late > 0 else video)]
    maps = ["-map", "0:v", "-map", "1:a"] if late > 0 else ["-map", "1:v", "-map", "0:a"]
    _ffmpeg(*inputs, *maps, "-c", "copy", str(src))
    return src


def _events(path: Path) -> tuple[float, float]:
    """Where (s from the start of ``path``, by its own timestamps) the white frame and the click
    of a :func:`_late_video` recording, or of its proxy, are."""
    ffmpeg = find_tool("ffmpeg")
    stats = "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-"
    read = [ffmpeg, "-v", "error", "-copyts", "-i", str(path)]
    lines = subprocess.run(
        [*read, "-map", "0:v:0", "-vf", stats, "-f", "null", "-"],
        check=True, capture_output=True, text=True, timeout=120,
    ).stdout.splitlines()  # fmt: skip
    frames = [
        (float(line.split("=")[1]), float(head.split("pts_time:")[1]))
        for head, line in zip(lines[::2], lines[1::2], strict=True)
    ]
    raw = subprocess.run(
        [*read, "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
        check=True, capture_output=True, timeout=120,
    ).stdout  # fmt: skip
    info = probe(path)
    click = info.astarts[0] + int(np.argmax(np.abs(np.frombuffer(raw, "<f4")) > 0.2)) / RATE
    return max(frames)[1] - info.fstart, click


@needs_ffmpeg
@pytest.mark.parametrize("case", ["whole", "window from 0", "whole without files"])
def test_a_video_that_starts_late_keeps_its_place_against_the_sound(tmp_path, monkeypatch, case):
    """An MPEG-PS whose video starts 0.66 s after its sound: its whole proxy, and a window from
    0, read beside the sound files had the picture 0.66 s early (ffmpeg starts a read without
    the file's own sound at its video): now the white frame and the click are where they are in
    the recording, within a frame and 5 ms, as read from the recording alone."""
    src = _late_video(tmp_path, LATE_S)
    assert probe(src).vstart == pytest.approx(LATE_S, abs=0.02)
    if case != "whole without files":
        _files(src)
    project = tmp_path / "p"
    project.mkdir()
    encodes = Encodes(real=True)
    media = _media(monkeypatch, encodes)
    if case == "window from 0":
        _window(media, project, src, 0.0, 5.0)
    else:
        _whole(media, project, src)

    [args] = encodes.calls
    assert bool(_wavs(args)) == (case != "whole without files")
    [out] = [f for f in (project / "ui" / "proxy").glob("*.mp4") if ".part" not in f.name]
    (flash, click), (want_flash, want_click) = _events(out), _events(src)
    assert abs(flash - want_flash) <= 1 / 25
    assert abs(click - want_click) <= 0.005


@needs_ffmpeg
def test_a_late_video_names_its_proxies_anew_and_one_that_starts_first_keeps_them(
    tmp_path, monkeypatch
):
    """The whole proxy of an MPEG-PS whose video starts late made beside its sound files had its
    picture early (above): its name changes, so it is made again. One whose video starts first
    keeps its name and, with the sound files, its whole proxy's command, to the argument."""
    for name in ("late", "first"):
        (tmp_path / name).mkdir()
    late, first = _late_video(tmp_path / "late", LATE_S), _late_video(tmp_path / "first", -0.3)
    assert probe(first).vstart == 0
    media = ui.Media()
    names = {}
    for src in (late, first):
        key = media._lookup(src)[0]
        assert key
        named = media._proxy_key(key)
        media.late_pictures.discard(key)  # the names main gave, which has no such mark
        names[src] = named, media._proxy_key(key)
    assert names[late][0] != names[late][1]
    assert names[first][0] == names[first][1]

    _files(first)
    project = tmp_path / "p"
    project.mkdir()
    encodes = Encodes()
    _whole(_media(monkeypatch, encodes), project, first)
    duration = probe(first).duration
    spans = ui_media._proxy_sound(first, 1, 0.0, duration)
    assert spans and spans.spans
    wavs, graph = ui_media._file_audio(spans.spans, duration, 0.0, "", input_idx=1)
    out = project / "ui" / "proxy" / "k.part.mp4"
    assert encodes.calls == [
        [
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(first), *wavs,
            "-map", "0:V:0", "-filter_complex", graph, "-map", "[a]", "-vf", _SCALE,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p",
            "-g", "30", "-fpsmax", "30", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(out),
        ]
    ]  # fmt: skip


@needs_ffmpeg
def test_a_matroska_video_that_starts_late_keeps_main_command_and_name(tmp_path, monkeypatch):
    """The late-picture read (:func:`ui_media._late_picture`) is of an MPEG-TS/PS only: a
    Matroska recording whose video starts 0.66 s after its sound keeps its whole proxy's plain
    command (no ``-copyts``, the plain scale) and its name, so no proxy of it is made again."""
    src = _late_video(tmp_path, LATE_S, ".mkv")
    streams = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=start_time", "-of", "default=nw=1:nk=1", str(src)],
        check=True, capture_output=True, text=True, timeout=60,
    ).stdout  # fmt: skip
    assert float(streams) == pytest.approx(LATE_S, abs=0.02)
    info = probe(src)
    assert info.vstart >= ui_media.LATE_PICTURE_S
    assert not ui_media._late_picture(info)

    media = ui.Media()
    key = media._lookup(src)[0]
    assert key
    named = media._proxy_key(key)
    media.late_pictures.discard(key)
    assert media._proxy_key(key) == named

    _files(src)
    project = tmp_path / "p"
    project.mkdir()
    encodes = Encodes()
    _whole(_media(monkeypatch, encodes), project, src)
    [args] = encodes.calls
    assert "-copyts" not in args
    assert args[args.index("-vf") + 1] == _SCALE
