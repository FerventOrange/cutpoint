"""The waveform of an analysed recording is computed from its sound files when they can be used
(sound step 5, PR B): a child process (``python -m cutpoint.envelope``) writes the PCM of
:func:`cutpoint.envelope.ffmpeg_args` from them, every track mixed as
:func:`cutpoint.sound.write_mix` mixes them (:func:`cutpoint.sound.mix_blocks`), and is run,
timed and stopped as ffmpeg is. Without usable files the command is the one before, to the
argument. Its envelope has a name of its own (``-s``), so one made before is made again once.

The recordings are made here (:mod:`_tsmedia`): each track a sine of its own pitch."""

from __future__ import annotations

import dataclasses
import io
import logging
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")

from _tsmedia import make_recording
from conftest import needs_ffmpeg, patch_ui
from cutpoint import cache, envelope, sound, stage, ui
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import find_tool, probe, ts_clock
from ui_helpers import PROC_WAIT_S, wait_until

pytestmark = pytest.mark.slow

RATE = 48000
ONSET_TOL_S = 0.03  # as tests/test_audio_clock.py judges a late track's onset


def _files(src: Path) -> sound.Clocked:
    assert sound.ensure(src) is not None
    clocked = sound.usable(src)
    assert clocked is not None
    return clocked


def _ffmpeg_args(src: Path, tracks: int) -> list[str]:
    return envelope.ffmpeg_args(str(src), tracks, video=ts_clock(probe(src)))


class Spawns:
    """``spawn`` faked at the process boundary: records each command; ``run`` says which run
    for real (at normal priority, so a busy machine does not starve them), the others start a
    child that writes nothing and exits 0. ``before`` runs before each spawn."""

    def __init__(
        self, run=lambda args: False, before=lambda args: None, stand_in=lambda args: None
    ) -> None:
        self.calls: list[list[str]] = []
        self.run, self.before, self.stand_in = run, before, stand_in
        self.real = ui.spawn

    def __call__(self, args: list[str], **kw: object) -> subprocess.Popen:
        self.calls.append(list(args))
        self.before(args)
        if self.run(args):  # ``stand_in`` may give the command to run in place of ``args``
            return self.real(self.stand_in(args) or args, **{**kw, "low_priority": False})
        return self.real([sys.executable, "-c", "pass"], binary=True, low_priority=False)


def _envelope(media: ui.Media, project: Path, src: Path) -> dict:
    """The envelope of ``src`` once its decode, if one is queued, is done."""
    first = media.envelope(project, str(src))
    assert first is not None
    if first != {"pending": True}:
        return first
    wait_until(lambda: not media.envelopes_running, PROC_WAIT_S, "the envelope decode to end")
    done = media.envelope(project, str(src))
    assert done is not None and done != {"pending": True}
    return done


def _folder(project: Path) -> Path:
    return project / ui.UI_DIR / "envelope"


def _names(project: Path) -> list[str]:
    folder = _folder(project)
    return sorted(f.name for f in folder.iterdir()) if folder.is_dir() else []


@pytest.fixture
def project(tmp_path: Path) -> Path:
    out = tmp_path / "p"
    out.mkdir()
    return out


@needs_ffmpeg
@pytest.mark.parametrize(
    "case", ["usable", "not analysed", "CUTPOINT_SOUND_FILES=0", "timeline copy", "re-muxed"]
)
def test_the_waveform_command_follows_the_files(tmp_path, project, monkeypatch, case):
    """With usable files the child of :func:`envelope.files_args` is spawned and its envelope
    named ``-s``; without them (not analysed, off, made from another file than the one read,
    here the timeline copy with no copy registered, or another number of tracks than the lookup
    said) ffmpeg's command before, to the argument, and the name before."""
    src = make_recording(tmp_path / "a.mkv", 6, [(0.0, None), (0.5, None)], rate=RATE, codec="aac")
    n = probe(src).audio_streams
    if case != "not analysed":
        clocked = _files(src)
    if case == "CUTPOINT_SOUND_FILES=0":
        monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    if case == "timeline copy":
        copy = dataclasses.replace(clocked.files, read={**clocked.files.read, "timeline": True})
        monkeypatch.setattr(
            sound, "for_clips", lambda *_a, **_k: sound.Clocked(copy, clocked.shift)
        )
    media = ui.Media()
    if case == "re-muxed":  # the lookup cached before a re-mux says one track more
        lookup = media._lookup

        def more(real, key=None):
            content, res = lookup(real, key)
            assert res is not None
            return content, (res[0], res[1], res[2] + 1, res[3])

        monkeypatch.setattr(media, "_lookup", more)
        n += 1
    spawns = Spawns()
    patch_ui(monkeypatch, "spawn", spawns)
    try:
        _envelope(media, project, src)
    finally:
        media.shutdown()
    key = media.key(src)
    if case == "usable":
        assert spawns.calls == [[sys.executable, "-m", "cutpoint.envelope", str(src), str(n)]]
        assert _names(project) == [f"{key}-{ui.ENVELOPE_VERSION}-s.json"]
    else:
        assert spawns.calls == [_ffmpeg_args(src, n)]
        assert _names(project) == [f"{key}-{ui.ENVELOPE_VERSION}.json"]


@needs_ffmpeg
@pytest.mark.parametrize("files_of", ["copy", "recording"])
def test_with_a_copy_read_only_files_made_from_it_are_used(
    tmp_path, project, monkeypatch, caplog, files_of
):
    """With a timeline copy registered the waveform reads the copy: files made from the copy are
    used (the files' child, named ``-s-c``), files made from the recording are not (ffmpeg reads
    the copy, one DEBUG line)."""
    src = make_recording(tmp_path / "a.mkv", 6, [(0.0, None), (0.5, None)], rate=RATE, codec="aac")
    n = probe(src).audio_streams
    clocked = _files(src)
    copy = tmp_path / "timeline.mkv"
    shutil.copy(src, copy)
    monkeypatch.setattr(stage, "timeline_copy", lambda p: str(copy) if p == str(src) else None)
    made = {**clocked.files.read, "timeline": files_of == "copy"}
    files = dataclasses.replace(clocked.files, read=made)
    monkeypatch.setattr(sound, "for_clips", lambda *_a, **_k: sound.Clocked(files, clocked.shift))
    media = ui.Media()
    spawns = Spawns()
    patch_ui(monkeypatch, "spawn", spawns)
    with caplog.at_level(logging.DEBUG, logger="cutpoint"):
        try:
            _envelope(media, project, src)
        finally:
            media.shutdown()
    told = [r.levelno for r in caplog.records if "are of the recording" in r.getMessage()]
    key, version = media.key(src), ui.ENVELOPE_VERSION
    if files_of == "copy":
        assert spawns.calls == [[sys.executable, "-m", "cutpoint.envelope", str(src), str(n)]]
        assert _names(project) == [f"{key}-{version}-s-c.json"]
        assert not told
    else:
        assert spawns.calls == [_ffmpeg_args(copy, n)]
        assert _names(project) == [f"{key}-{version}-c.json"]
        assert told and set(told) == {logging.DEBUG}  # said on each of the two requests


def test_a_decode_started_after_the_copy_changed_is_not_stored(tmp_path, project, monkeypatch):
    """The envelope is named when asked for but reads the file chosen when its decode starts: a
    decode that starts after a timeline copy was registered (asked for without) runs nothing and
    writes nothing and forgets the key's probe (no error is kept, so the next call is not
    refused): the next call probes and names it anew."""
    src = tmp_path / "a.mkv"
    src.write_bytes(b"x")
    monkeypatch.setattr(stage, "timeline_copy", lambda p: str(tmp_path / "timeline.mkv"))
    media = ui.Media()
    spawns = Spawns()
    patch_ui(monkeypatch, "spawn", spawns)
    out = _folder(project) / "k.json"
    media.envelope_asked["k"] = time.monotonic()
    try:
        media._decode_envelope(project, src, "k", 2, out, None, False)
    finally:
        media.shutdown()
    assert not spawns.calls and not out.exists()
    assert "k" not in media.envelope_errors


def test_a_key_marked_for_a_copy_it_was_not_named_for_is_probed_again(
    tmp_path, project, monkeypatch
):
    """A key named without a timeline copy whose probe read one (the copy was registered between
    the two, then gone) has its waveform decode refused; the refusal forgets the probe, so the
    next request probes it again and decodes, instead of being refused for good."""
    src = tmp_path / "a.mkv"
    src.write_bytes(b"x")
    monkeypatch.setattr(stage, "timeline_copy", lambda p: None)
    media = ui.Media()
    writes: list[Path] = []
    monkeypatch.setattr(media, "_write_envelope", lambda _p, _r, _t, out, **_k: writes.append(out))
    probes: list[str] = []

    def probe_again(_real, key):
        probes.append(key)
        media.probed[key] = (False, 3.0, 2, "")
        return True

    monkeypatch.setattr(media, "_probe", probe_again)
    content = media.key(src)
    assert content is not None
    media.probed[content] = (False, 3.0, 2, "")
    media.copy_reads.add(content)  # what the probe did when the copy was registered
    try:
        assert media.envelope(project, str(src)) == {"pending": True}
        wait_until(lambda: not media.envelopes_running, PROC_WAIT_S, "the envelope decode to end")
        assert not writes and content not in media.probed
        assert content not in media.copy_reads and content not in media.envelope_errors
        assert media.envelope(project, str(src)) == {"pending": True}
        wait_until(lambda: not media.envelopes_running, PROC_WAIT_S, "the envelope decode to end")
    finally:
        media.shutdown()
    assert probes == [content] and len(writes) == 1


def _child_and_ffmpeg(src: Path, tracks: int) -> tuple[bytes, bytes]:
    """The PCM of the files' child and of ffmpeg's command for ``src``."""
    child = subprocess.run(envelope.files_args(str(src), tracks), capture_output=True, timeout=120)
    assert child.returncode == 0, child.stderr.decode(errors="replace")
    args = _ffmpeg_args(src, tracks)
    done = subprocess.run([find_tool("ffmpeg"), *args[1:]], capture_output=True, check=True)
    return child.stdout, done.stdout


def _shrunk(pcm: bytes) -> tuple[float, list[float]]:
    return envelope.shrink(envelope.read_peaks(io.BytesIO(pcm)))


# The envelope's values are on a grid of 0.001 (envelope.shrink); two values one step apart can
# differ by a little more than 0.001 as floats (0.092 - 0.091), hence half a step more.
ONE_STEP = 0.0015
# The files are decoded by PyAV's ffmpeg libraries (the pinned av), the reference by the ffmpeg
# found, which may be older (6.1 is supported), and their AAC decodes can differ a little (on
# ffmpeg 6.1.1 the MP4 matched and an MKV, which that ffmpeg starts 20 ms early, was 0.004 off).
# 0.01 leaves room for other versions and stays under a wrong mix of the three tracks: one track
# 20 ms late 0.04, one missing 0.07, one 3 dB off 0.07.
AAC_TOL = 0.01


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "tracks", "codec", "tol", "extra_ok"),
    [
        ("mkv", 1, "pcm_s16le", ONE_STEP, 0),
        ("mkv", 2, "pcm_s16le", ONE_STEP, 0),
        ("mkv", 3, "pcm_s16le", ONE_STEP, 0),
        ("mp4", 3, "aac", AAC_TOL, 1),
    ],
)
def test_the_files_envelope_is_the_ffmpeg_envelope(tmp_path, ext, tracks, codec, tol, extra_ok):
    """One to three tracks, the second ending early: the envelope from the files is ffmpeg's.
    PCM, which every ffmpeg decodes alike, has the same length and each value within one rounding
    step; an AAC MP4 (what most recordings are) within ``AAC_TOL``, where an older ffmpeg may
    keep the codec's end padding and give one more value at the end."""
    # The second track ends 25 ms into a 50 ms bucket, so a fraction of a millisecond more or
    # less of it does not move a value into the next bucket (at exactly 4.0 s it would).
    spans = [(0.0, None), (0.0, 4.025), (0.0, None)][:tracks]
    src = make_recording(tmp_path / f"a.{ext}", 6, spans, channels=2, rate=RATE, codec=codec)
    _files(src)
    child, ffmpeg = _child_and_ffmpeg(src, tracks)
    (step, got), (step_ff, want) = _shrunk(child), _shrunk(ffmpeg)

    assert step == step_ff
    assert len(got) > 100
    assert 0 <= len(want) - len(got) <= extra_ok  # the files side is never the longer one
    assert max(abs(a - b) for a, b in zip(got, want, strict=False)) <= tol


@needs_ffmpeg
def test_the_files_envelope_of_a_ts_shows_a_late_track_at_its_time(tmp_path):
    """An MPEG-TS whose second track starts 5 s in, after the first has ended at 2 s: the files'
    PCM is silent between them and the late track comes in at 5 s."""
    late_s = 5.0
    src = make_recording(tmp_path / "a.ts", 8, [(0.0, 2.0), (late_s, None)], rate=RATE)
    assert not _files(src).files.read.get("timeline")
    child, _ = _child_and_ffmpeg(src, 2)
    pcm = np.abs(np.frombuffer(child, "<i2").astype(np.int32))
    after = 3 * envelope.RATE  # after the first track's end
    onset = (after + int(np.argmax(pcm[after:] > 1000))) / envelope.RATE

    assert pcm[after : int(4.5 * envelope.RATE)].max() < 100  # silence before it
    assert onset == pytest.approx(late_s, abs=ONSET_TOL_S)


MID_READ = (
    "import sys; sys.stdout.buffer.write(b'\\x00\\x40' * 8000); sys.stdout.buffer.flush(); "
    f"sys.exit({envelope.FILES_GONE})"
)  # one second of loud PCM, then FILES_GONE: a file vanished while it was read


@needs_ffmpeg
@pytest.mark.parametrize("when", ["before the read", "mid-read"])
def test_files_removed_meanwhile_fall_back_to_ffmpeg_once(
    tmp_path, project, monkeypatch, caplog, when
):
    """The files removed after the check (the cache limit): the child writes nothing, or (mid-read)
    some PCM, and exits with FILES_GONE; the parent then runs ffmpeg's command once, under the
    name before, and never keeps what the child wrote (a short waveform served for good)."""
    src = make_recording(tmp_path / "a.mkv", 6, [(0.0, None), (0.0, None)], rate=RATE, codec="aac")
    _files(src)
    folder = cache.source_folder(src) / sound.FOLDER

    def remove(args: list[str]) -> None:
        if "cutpoint.envelope" in args:  # mid-read: the stand-in child ignores them, as gone
            shutil.rmtree(folder)

    def partial(args: list[str]) -> list[str] | None:
        if "cutpoint.envelope" in args and when == "mid-read":
            return [sys.executable, "-c", MID_READ]
        return None

    spawns = Spawns(run=lambda args: True, before=remove, stand_in=partial)
    patch_ui(monkeypatch, "spawn", spawns)
    media = ui.Media()
    try:
        with caplog.at_level(logging.INFO, logger="cutpoint"):
            got = _envelope(media, project, src)
        assert media.envelope(project, str(src)) == got  # cached: no decode again
    finally:
        media.shutdown()

    assert spawns.calls == [envelope.files_args(str(src), 2), _ffmpeg_args(src, 2)]
    assert len(got["peaks"]) > 100 and max(got["peaks"]) > 0.1
    done = subprocess.run(
        [find_tool("ffmpeg"), *_ffmpeg_args(src, 2)[1:]], capture_output=True, check=True
    )
    assert (got["step"], got["peaks"]) == _shrunk(done.stdout)  # ffmpeg's, not the 1 s partial
    assert _names(project) == [f"{media.key(src)}-{ui.ENVELOPE_VERSION}.json"]
    assert sum("were removed meanwhile" in r.getMessage() for r in caplog.records) == 1
    if when == "before the read":
        child = subprocess.run(envelope.files_args(str(src), 2), capture_output=True, timeout=120)
        assert (child.returncode, child.stdout) == (envelope.FILES_GONE, b"")


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_a_file_removed_mid_read_reports_the_files_gone(monkeypatch, error):
    """A sound file that vanishes (or is being removed, on Windows) after some blocks were
    written: :func:`envelope.write_files_pcm` is False (the caller discards the stream) and the
    block generator is closed, which closes the files it reads."""
    closed: list[bool] = []

    def blocks(*_a, **_k):
        try:
            yield np.ones(100, dtype="<i2")
            raise error("gone")
        finally:
            closed.append(True)

    monkeypatch.setattr(envelope, "usable_files", lambda *_a, **_k: object())
    monkeypatch.setattr(sound, "mix_blocks", blocks)
    out = io.BytesIO()

    assert envelope.write_files_pcm(Path("a.mkv"), 1, out) is False
    assert out.getvalue() == np.ones(100, dtype="<i2").tobytes()  # written, so to be discarded
    assert closed == [True]


@needs_ffmpeg
def test_a_failing_files_child_is_named_in_the_error(tmp_path, project, monkeypatch):
    """The files' child exiting 1 (not FILES_GONE) is an error that names the sound files
    reader, not ffmpeg, which did not run; no fallback run, nothing cached."""
    src = make_recording(tmp_path / "a.mkv", 6, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    spawns = Spawns(
        run=lambda args: True,
        stand_in=lambda args: [sys.executable, "-c", "import sys; sys.exit(1)"],
    )
    patch_ui(monkeypatch, "spawn", spawns)
    media = ui.Media()
    try:
        assert media.envelope(project, str(src)) == {"pending": True}
        wait_until(lambda: not media.envelopes_running, PROC_WAIT_S, "the decode to end")
        with pytest.raises(FFmpegError, match=r"the sound files reader could not decode.*exit 1"):
            media.envelope(project, str(src))
    finally:
        media.shutdown()
    assert spawns.calls == [envelope.files_args(str(src), 1)]
    assert not _names(project)


DAMAGE = "noise=amount='if(between(pts*tb\\,8\\,10)\\,2\\,0)'"  # every 2nd byte of 8-10 s


def _damaged(tmp_path: Path, kind: str) -> Path:
    """A 12 s recording whose sound files are made: a few packets of its track failed (``listed``,
    or ``unlisted`` when the record then lists fewer than failed), or of two tracks none of the
    second decodes (``left out``)."""
    tone = "0.1*sin(2*PI*440*t)|0.1*sin(2*PI*440*t)"  # stereo: a mono track kept a frame
    args = ["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=25:duration=12"]
    args += ["-f", "lavfi", "-i", f"aevalsrc='{tone}':s={RATE}:d=12", "-map", "0:v"]
    args += ["-map", "1:a"] * (2 if kind == "left out" else 1)
    base, src = tmp_path / "base.mkv", tmp_path / "damaged.mkv"
    ffmpeg = [find_tool("ffmpeg"), "-v", "error", "-y"]
    code = ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]
    subprocess.run([*ffmpeg, *args, *code, str(base)], check=True, timeout=120)
    which, bsf = ("-bsf:a:1", "noise=amount=2") if kind == "left out" else ("-bsf:a:0", DAMAGE)
    subprocess.run(
        [*ffmpeg, "-i", str(base), "-map", "0", "-c", "copy", which, bsf, str(src)],
        check=True,
        timeout=120,
    )
    return src


@needs_ffmpeg
@pytest.mark.parametrize("kind", ["listed", "left out", "unlisted"])
def test_the_waveform_of_failed_packets_follows_the_clips_export(
    tmp_path, project, monkeypatch, kind
):
    """A recording the analysis reads with ffmpeg (packets that did not decode) has the files'
    waveform when a clips export reads the files (``-s``, made again once whatever was made
    before: the name before is not read), the files child mixing the tracks that have a file; when
    more failed than the record lists it is ffmpeg's command before and the name before."""
    if kind == "unlisted":
        monkeypatch.setattr(sound, "LISTED", 1)
    src = _damaged(tmp_path, "listed" if kind == "unlisted" else kind)
    assert sound.ensure(src) is not None and sound.usable(src) is None
    n = probe(src).audio_streams
    media = ui.Media()
    key, v = media.key(src), ui.ENVELOPE_VERSION
    old = {"step": 0.05, "peaks": [0.5]}  # made before from the recording's own sound
    _folder(project).mkdir(parents=True)
    cache.save_json(_folder(project) / f"{key}-{v}.json", old)
    spawns = Spawns()
    patch_ui(monkeypatch, "spawn", spawns)
    try:
        made = _envelope(media, project, src)
    finally:
        media.shutdown()
    if kind == "unlisted":
        assert sound.for_clips(src) is None
        assert spawns.calls == [] and made == old  # as before: the envelope made before is served
    else:
        assert spawns.calls == [envelope.files_args(str(src), n)]
        assert _names(project) == [f"{key}-{v}-s.json", f"{key}-{v}.json"]


@needs_ffmpeg
def test_the_envelope_names_old_and_from_files(tmp_path, project, monkeypatch):
    """An envelope made before is served while the files are absent and made again once (as
    ``-s``) when they are there; an ``-s`` one is served without asking whether the files can
    be used; ``prune_envelopes`` keeps all four names of a source."""
    src = make_recording(tmp_path / "a.mkv", 6, [(0.0, None)], rate=RATE, codec="aac")
    media = ui.Media()
    key = media.key(src)
    v = ui.ENVELOPE_VERSION
    folder = _folder(project)
    folder.mkdir(parents=True)
    old = {"step": 0.05, "peaks": [0.5]}
    cache.save_json(folder / f"{key}-{v}.json", old)
    spawns = Spawns(run=lambda args: True)
    patch_ui(monkeypatch, "spawn", spawns)
    try:
        assert _envelope(media, project, src) == old  # not analysed: as before
        assert not spawns.calls
        _files(src)
        made = _envelope(media, project, src)  # analysed: made again from the files, once
        assert spawns.calls == [envelope.files_args(str(src), 1)]
        assert made != old and len(made["peaks"]) > 100

        def asked(*_a, **_k):
            raise AssertionError("the sound files' rule asked")

        monkeypatch.setattr(sound, "usable", asked)
        monkeypatch.setattr(sound, "for_clips", asked)
        assert media.envelope(project, str(src)) == made
    finally:
        media.shutdown()

    four = sorted(f"{key}-{v}{end}{s}.json" for end in ("", "-end") for s in ("", "-s"))
    for name in four:
        if not (folder / name).exists():
            cache.save_json(folder / name, old)
    cache.save_json(folder / f"{'f' * 16}-{v}-s.json", old)  # of a source that left
    pruned = ui.Media()
    pruned.prune_envelopes(project, [str(src)])
    assert _names(project) == four


@needs_ffmpeg
@pytest.mark.parametrize("stop", ["timeout", "shutdown"])
def test_the_child_is_timed_and_stopped_as_ffmpeg_is(tmp_path, project, monkeypatch, stop):
    """The files' child goes through the same spawn: over ``ENVELOPE_TIMEOUT_S`` it is killed
    and the error kept, no fallback run; at shutdown it is stopped (as tests/test_ui_frames.py
    checks of ffmpeg's)."""
    src = make_recording(tmp_path / "a.mkv", 6, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    started: list[subprocess.Popen] = []
    asked: list[list[str]] = []
    real_spawn = ui.spawn

    def silent(args: list[str], **_kw: object) -> subprocess.Popen:
        asked.append(list(args))
        # through the real spawn: its own process group, as kill_tree expects
        proc = real_spawn([sys.executable, "-c", "import time; time.sleep(600)"], binary=True)
        started.append(proc)
        return proc

    if stop == "timeout":
        patch_ui(monkeypatch, "ENVELOPE_TIMEOUT_S", 0.5)
    patch_ui(monkeypatch, "spawn", silent)
    media = ui.Media()
    try:
        assert media.envelope(project, str(src)) == {"pending": True}
        if stop == "timeout":
            wait_until(lambda: not media.envelopes_running, PROC_WAIT_S, "the decode to end")
            with pytest.raises(FFmpegError, match="took longer than"):
                media.envelope(project, str(src))
        else:
            wait_until(lambda: started and media.procs, PROC_WAIT_S, "the decode to start")
            media.shutdown()
        wait_until(
            lambda: not media.procs and started[0].poll() is not None,
            PROC_WAIT_S,
            "the child to end",
        )
        assert asked == [envelope.files_args(str(src), 1)]
        assert not _names(project)
    finally:
        media.shutdown()
        for proc in started:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "spans", "codec"),
    [
        ("mp4", [(0.0, None)], "aac"),
        ("mkv", [(0.0, None), (0.0, 4.0), (0.0, None)], "aac"),
        ("ts", [(0.0, None), (3.0, None)], "mp2"),
    ],
    ids=["mp4 one track", "mkv three tracks", "ts late track"],
)
@pytest.mark.parametrize("duration", [None, 4.5])
def test_mix_blocks_are_what_write_mix_writes(tmp_path, ext, spans, codec, duration):
    """:func:`sound.mix_blocks` yields the 16-bit samples :func:`sound.write_mix` writes, in
    blocks of ``BLOCK_S`` (the last shorter): the block size its 16-bit frames depend on."""
    src = make_recording(tmp_path / f"a.{ext}", 12, spans, rate=RATE, codec=codec)
    clocked = _files(src)
    numbers = range(len(spans))
    wav = tmp_path / "mix.wav"
    sound.write_mix(clocked, numbers, wav, duration=duration)
    with wave.open(str(wav)) as w:
        written = w.readframes(w.getnframes())
    blocks = list(sound.mix_blocks(clocked, numbers, sound.MIX_RATE, duration=duration))

    assert all(b.dtype == np.dtype("<i2") for b in blocks)
    assert b"".join(b.tobytes() for b in blocks) == written
    step = round(sound.BLOCK_S * sound.MIX_RATE)
    assert [len(b) for b in blocks[:-1]] == [step] * (len(blocks) - 1)
    assert 0 < len(blocks[-1]) <= step
