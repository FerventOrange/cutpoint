"""A clip export from a recording without sound files (not analysed yet, or removed by the cache
limit) makes them first, as the analysis does, and takes every clip's sound and its loudness
measurement from them (#1978, step 4c). Without room for them, or with
``CUTPOINT_SOUND_FILES=0``, it reads the recording's sound as before.

The recordings are made here (:mod:`_tsmedia`): each track a sine of its own pitch.

The browser workspace's Jobs panel (``web/util.js`` ``soundReading``) matches the leading words
of the export's lines about the sound files; the tests pin them (:data:`UI_WORDS`)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from _tsmedia import make_recording
from conftest import needs_ffmpeg
from cutpoint import cache, cli, encode, ffmpeg_utils, progress, sound, sources, timing
from cutpoint.ffmpeg_utils import probe

pytestmark = [pytest.mark.slow, pytest.mark.ffmpeg]

CLIPS = ((1.0, 3.0), (6.0, 8.0))
MAKING = "Reading the sound of"
UI_WORDS = {  # what the workspace's Jobs line depends on: reword there too
    "reading": "Reading the sound of ",
    "once": " for its sound files (once",
    "percent": "sound files of ",
    "waiting": "Waiting for another run to read the sound of ",
    "closing": "Sound files of ",  # these two are not read there: they must only differ from
    "made": " made (",  # the percent line (the capital S), so that they end the status
}


@pytest.fixture
def runs(monkeypatch) -> list[list[str]]:
    """Every ffmpeg run of the export and its measurements, as given."""
    calls: list[list[str]] = []
    real_encode, real_utils = encode.run, ffmpeg_utils.run

    def record(real):
        def run(args, **kw):
            calls.append([str(a) for a in args])
            return real(args, **kw)

        return run

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(encode, "run", record(real_encode))
    monkeypatch.setattr(ffmpeg_utils, "run", record(real_utils))
    return calls


def _dir(home: Path) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    return home


def _project(home: Path, src: Path) -> Path:
    project = home / "projects" / "p"
    project.mkdir(parents=True, exist_ok=True)
    segs = [{"source": str(src), "start": a, "end": b, "label": "x"} for a, b in CLIPS]
    (project / "seg.json").write_text(json.dumps(segs), encoding="utf-8")
    return project


def _clips(project: Path, *extra: str) -> int:
    seg = str(project / "seg.json")
    return cli.main(["clips", "p", "--segments", seg, "--compress-peaks", "light", *extra])


def _exports(runs: list[list[str]]) -> list[list[str]]:
    return [r for r in runs if "aac" in r]


def _measures(runs: list[list[str]]) -> list[list[str]]:
    return [r for r in runs if any("ebur128" in a for a in r)]


def _inputs(run: list[str]) -> list[str]:
    return [run[i + 1] for i, a in enumerate(run) if a == "-i"]


def _hashes(src: Path) -> dict[str, str]:
    """sha256 of each file of the sound folder of ``src`` (its sidecar included)."""
    folder = cache.source_dir(src) / sound.FOLDER
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.suffix in {".wav", ".json"}
    }


def _making(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(MAKING)]


def _closing(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Sound files of ")]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("name", "tracks", "off"),
    [
        ("a.mp4", [(0.0, None)], 0.0),
        ("a.mkv", [(0.3, None), (0.0, None)], 1.5),
        ("a.ts", [(0.0, None), (0.02, None)], 0.0),
    ],
    ids=["mp4", "mkv two tracks, offset", "ts two tracks"],
)
def test_an_export_makes_the_missing_sound_files_first(
    home, runs, caplog, monkeypatch, name, tracks, off
):
    """Never analysed: one line, the files made as the analysis makes them (to the byte), and
    every clip, its peak measurement included, read from them, the line that ends the making
    after them; a second export makes nothing again and says nothing of it."""
    monkeypatch.setattr(timing, "PROGRESS_S", 0.0)  # the progress line is logged too
    src = make_recording(_dir(home) / name, 10, tracks, off=off, rate=48000, codec="aac")
    project = _project(home, src)

    with caplog.at_level(logging.INFO, logger="cutpoint"):
        assert _clips(project) == 0

    assert _making(caplog) == [f"{MAKING} {name} for its sound files (once)"]
    assert _making(caplog)[0] == f"{UI_WORDS['reading']}{name}{UI_WORDS['once']})"
    assert len(_closing(caplog)) == 1
    closing = _closing(caplog)[0]
    assert closing.startswith(f"{UI_WORDS['closing']}{name}{UI_WORDS['made']}")
    assert re.fullmatch(rf"Sound files of {re.escape(name)} made \(\d+ s\)", closing)
    messages = [r.getMessage() for r in caplog.records]
    assert messages.index(closing) == max(
        i
        for i, m in enumerate(messages)
        if name in m and m.startswith(("Sound files", "  sound files"))
    )
    assert any(m.startswith(f"  {UI_WORDS['percent']}{name}: ") for m in messages)
    assert sound.usable(src) is not None
    for r in [*_exports(runs), *_measures(runs)]:
        assert any(i.endswith(".wav") for i in _inputs(r)), r
    assert len(_exports(runs)) == len(CLIPS)
    assert len(_measures(runs)) >= len(CLIPS)

    made = _hashes(src)
    (cache.source_dir(src) / sound.FOLDER / sound.SIDECAR).unlink()
    assert sound.ensure(src) is not None  # as the analysis makes them
    assert _hashes(src) == made

    caplog.clear()
    runs.clear()
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        assert _clips(project, "--force") == 0
    assert _making(caplog) == []
    assert _closing(caplog) == []
    assert _hashes(src) == made
    assert all(any(i.endswith(".wav") for i in _inputs(r)) for r in _exports(runs))


@needs_ffmpeg
def test_without_room_or_switched_off_the_export_reads_the_recording(
    home, runs, caplog, monkeypatch
):
    """Too little free space: one WARNING naming the recording and the reason, then the export
    as before the files; ``CUTPOINT_SOUND_FILES=0``: no files and no line. Neither fails."""
    src = make_recording(
        _dir(home) / "a.mkv", 10, [(0.0, None), (0.0, None)], rate=48000, codec="aac"
    )
    project = _project(home, src)
    real = sound.shutil.disk_usage
    monkeypatch.setattr(
        sound.shutil,
        "disk_usage",
        lambda p: real(p)._replace(free=1),  # the probe of the disk
    )

    with caplog.at_level(logging.INFO, logger="cutpoint"):
        assert _clips(project) == 0

    told = [r for r in caplog.records if "no sound files made" in r.getMessage()]
    assert [r.levelno for r in told] == [logging.WARNING]
    assert told[0].getMessage().startswith("a.mkv: no sound files made: too little free space")
    assert told[0].getMessage().endswith(sound.READ_INSTEAD)
    assert sound.load(src) is None
    assert not any(i.endswith(".wav") for r in runs for i in _inputs(r))

    monkeypatch.setattr(sound.shutil, "disk_usage", real)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        assert _clips(project, "--force") == 0
    assert _making(caplog) == []
    assert not (cache.source_dir(src) / sound.FOLDER / sound.SIDECAR).exists()


@needs_ffmpeg
def test_extend_makes_them_too(home, runs, caplog, monkeypatch):
    """``extend`` of clips exported without the files (here switched off) makes them before it
    measures or encodes, and reads every clip from them."""
    src = make_recording(
        _dir(home) / "a.ts", 12, [(0.0, None), (0.02, None)], rate=48000, codec="aac"
    )
    project = _project(home, src)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    assert _clips(project) == 0
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    runs.clear()

    with caplog.at_level(logging.INFO, logger="cutpoint"):
        argv = ["extend", str(project / "clips"), "--seconds", "1", "--no-speech-aware"]
        assert cli.main(argv) == 0

    assert _making(caplog) == [f"{MAKING} a.ts for its sound files (once)"]
    assert len(_exports(runs)) == len(CLIPS)
    assert _measures(runs)
    for r in [*_exports(runs), *_measures(runs)]:
        assert any(i.endswith(".wav") for i in _inputs(r)), r


@needs_ffmpeg
def test_a_ctrl_c_while_they_are_made_leaves_none_that_count(home, monkeypatch):
    """A Ctrl+C after the first track's file is in place and before the second's: no sidecar, no
    temp file, nothing a later run takes for complete; the next export makes them all."""
    src = make_recording(
        _dir(home) / "a.mkv", 6, [(0.0, None), (0.0, None)], rate=48000, codec="aac"
    )
    real = cache.retry_locked
    moved: list[Path] = []

    def replace(op, path, *a, **kw):
        if path.suffix == ".wav" and moved:
            raise KeyboardInterrupt  # at the second file's move: once, then never again
        got = real(op, path, *a, **kw)
        if path.suffix == ".wav":
            moved.append(path)
        return got

    monkeypatch.setattr(sound.cache, "retry_locked", replace)
    with pytest.raises(KeyboardInterrupt):
        sound.for_export([(src, probe(src))])
    monkeypatch.setattr(sound.cache, "retry_locked", real)

    folder = cache.source_dir(src) / sound.FOLDER
    assert [p.name for p in moved] == ["track-0.wav"]
    assert not (folder / sound.SIDECAR).exists()
    assert list(folder.glob("*.tmp.wav")) == []
    assert sound.load(src) is None and sound.usable(src) is None

    sound.for_export([(src, probe(src))])
    files = sound.load(src)
    assert files is not None
    assert [t.file is not None for t in files.tracks] == [True, True]


@needs_ffmpeg
def test_an_export_waits_for_another_run_making_them(home, monkeypatch, caplog, capsys):
    """Another run holds the lock of the source's sound folder: the export waits (as the
    analysis does), its INFO line and its step saying so in the same words, and uses that run's
    files, never making them a second time nor saying it reads the sound."""
    src = make_recording(_dir(home) / "a.mp4", 6, [(0.0, None)], rate=48000, codec="aac")
    info = probe(src)
    waiting = threading.Event()
    passes: list[str] = []
    real_pass = sound._pass

    def counted(*a, **kw):
        passes.append(threading.current_thread().name)
        return real_pass(*a, **kw)

    class Waiting(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.getMessage().startswith("Waiting for another run"):
                waiting.set()

    handler = Waiting()
    logging.getLogger("cutpoint.sound").addHandler(handler)
    monkeypatch.setattr(sound, "_pass", counted)
    done = SimpleNamespace(error=None)

    def export() -> None:
        try:
            sound.for_export([(src, info)])
        except BaseException as err:  # noqa: BLE001 - reported by the test thread
            done.error = err

    cdir = cache.source_dir(src)
    other = threading.Thread(target=export, name="export", daemon=True)
    caplog.set_level(logging.INFO, logger="cutpoint")  # the line the export waits with
    monkeypatch.setenv(progress.ENV, "1")
    try:
        with progress.run(progress.EDIT_STEPS) as steps:
            steps.start("clips")
            with sound._lock(cdir, src):  # the other run
                other.start()
                assert waiting.wait(20), "the export did not wait for the lock"
                import av  # noqa: PLC0415

                assert sound._make(src, cdir, av.library_versions) is not None
            other.join(30)
            assert not other.is_alive(), "the export did not finish after the lock was released"
    finally:
        logging.getLogger("cutpoint.sound").removeHandler(handler)
    assert done.error is None
    lines = [json.loads(x.split(" ", 1)[1]) for x in capsys.readouterr().err.splitlines()]
    details = [x["detail"] for x in lines if x["step"] == "clips" and x["state"] == "running"]
    seen = [d for i, d in enumerate(details) if i == 0 or d != details[i - 1]]
    assert seen == [None, "waiting for another run to read the sound of a.mp4", None]
    told = [r.getMessage() for r in caplog.records]
    assert "Waiting for another run to read the sound of a.mp4 for its sound files" in told
    assert UI_WORDS["waiting"] + "a.mp4 for its sound files" in told
    assert _making(caplog) == []
    # it made nothing: its closing line names the other run and has no time
    assert _closing(caplog) == [UI_WORDS["closing"] + "a.mp4 made by another run"]
    assert passes == ["MainThread"]
    assert sound.load(src) is not None


@needs_ffmpeg
def test_several_recordings_to_read_are_counted(home, caplog):
    """Only the recordings whose files are missing are counted, in the line of each."""
    made = make_recording(_dir(home) / "a.mp4", 4, [(0.0, None)], rate=48000, codec="aac")
    assert sound.ensure(made) is not None
    srcs = [
        made,
        *(make_recording(home / n, 4, [(0.0, None)], codec="aac") for n in ("b.mp4", "c.mkv")),
    ]

    with caplog.at_level(logging.INFO, logger="cutpoint"):
        sound.for_export([(s, probe(s)) for s in srcs])

    assert _making(caplog) == [
        f"{MAKING} b.mp4 for its sound files (once; 1 of 2)",
        f"{MAKING} c.mkv for its sound files (once; 2 of 2)",
    ]


@needs_ffmpeg
def test_the_clip_plan_reads_the_files_made_for_it(home, runs, monkeypatch):
    """The smart tail of a transcribed recording without an analysis WAV or sound files (the
    cache limit removed them) reads sound windows while the clips are planned: those come from
    the files made first, never from the recording."""
    src = make_recording(_dir(home) / "a.mkv", 10, [(0.0, None)], rate=48000, codec="aac")
    words = [("hello", 1.2, 1.6), ("there", 1.8, 2.4), ("friend", 2.5, 2.9)]
    segment = {
        "start": 1.2,
        "end": 2.9,
        "text": " hello there friend",
        "words": [{"word": f" {w}", "start": a, "end": b, "probability": 0.9} for w, a, b in words],
    }
    (cache.source_dir(src) / "transcript-small.json").write_text(json.dumps([segment]))
    read: list[tuple[float, float]] = []
    decoded: list[object] = []
    real_window, real_decode = sources.read_pcm_window, ffmpeg_utils.decode_pcm
    monkeypatch.setattr(
        sources,
        "read_pcm_window",
        lambda s, i, a, b: read.append((a, b)) or real_window(s, i, a, b),
    )
    monkeypatch.setattr(
        ffmpeg_utils, "decode_pcm", lambda *a, **k: decoded.append(a) or real_decode(*a, **k)
    )

    assert _clips(_project(home, src)) == 0

    assert read, "the plan read no sound window (no smart tail?)"
    assert decoded == [], "a sound window was read from the recording"
    assert all(any(i.endswith(".wav") for i in _inputs(r)) for r in _exports(runs))
