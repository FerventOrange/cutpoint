"""PlanMemo (#1354 PR B, F12): the per-row tails and per-source speech maps a plan reuses miss
when any input they read changes."""

from __future__ import annotations

import json
import wave
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from conftest import media_info
from cutpoint import boundaries, cache, clips, planning, sources, telemetry
from cutpoint.events import voice as VO
from cutpoint.events.tails import EventTailSettings
from cutpoint.tail import TailResult, TailSettings

SRC = "D:/rec/a.mp4"  # as recorded; read from the file the test writes
WORDS = [{"start": 10.0, "end": 10.4, "word": "hello."}, {"start": 30.0, "end": 30.5, "word": "x"}]
EVENTS = {str(Path(SRC)): [{"kind": "audio", "label": "Laughter", "start": 12.0, "end": 13.0}]}


class Env:
    """plan_edges over one written source file, with smart_tail, event_tail and
    build_speech_map counted (and faked: no audio is read)."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.file = tmp_path / "a.mp4"
        self.file.write_bytes(b"\0" * 64)
        self.project = tmp_path / "project"
        self.project.mkdir()
        self.calls = {"smart_tail": 0, "event_tail": 0, "build_speech_map": 0}
        self.memo = planning.PlanMemo()
        self.rows = [{"id": "c1", "source": SRC, "start": 8.0, "end": 11.0, "label": "a"}]
        self.tail = TailSettings()
        self.event_settings = EventTailSettings()
        self.speech = boundaries.SpeechSettings()
        self.events: dict[str, list[dict[str, Any]]] = json.loads(json.dumps(EVENTS))
        self.language: str | None = None

        def smart_tail(start, end, words, audio, settings, limit):
            self.calls["smart_tail"] += 1
            return TailResult(min(limit, end + 1.0), 1.0, "fake tail")

        def event_tail(start, end, words, events, settings, limit):
            self.calls["event_tail"] += 1
            return end, None, []

        def build_speech_map(src, words, events, settings):
            self.calls["build_speech_map"] += 1
            span = boundaries.Span(10.0, 10.4, frozenset({"word"}), "hello.")
            return boundaries.SpeechMap([span], settings)

        monkeypatch.setattr(clips, "smart_tail", smart_tail)
        monkeypatch.setattr(clips, "event_tail", event_tail)
        monkeypatch.setattr(planning.boundaries, "build_speech_map", build_speech_map)
        monkeypatch.setattr(sources, "source_words", lambda src, language=None: list(WORDS))

    def cdir(self) -> Path:
        out = cache.source_dir(self.file)
        out.mkdir(parents=True, exist_ok=True)
        return out

    def plan(self, memo: planning.PlanMemo | None = None) -> list[tuple[float, float]]:
        out = clips.plan_edges(
            [dict(r) for r in self.rows],
            self.project,
            io_paths={SRC: self.file},
            infos={SRC: media_info(self.file, duration=60.0)},
            tail=self.tail,
            events=self.events,
            event_settings=self.event_settings,
            speech=self.speech,
            language=self.language,
            memo=self.memo if memo is None else memo,
        )
        return [(p.start, p.end) for p in out]

    def missed(self, change: Callable[[Env], None]) -> dict[str, int]:
        """The calls a plan makes after ``change``, once the memo holds the plan before."""
        self.plan()
        before = dict(self.calls)
        self.plan()
        assert self.calls == before  # the same plan again: every tail and map from the memo
        change(self)
        self.plan()
        return {k: self.calls[k] - before[k] for k in self.calls}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    return Env(tmp_path, monkeypatch)


def _rewrite_source(e: Env) -> None:
    e.file.write_bytes(b"\1" * 80)


def _transcript(e: Env) -> None:
    (e.cdir() / "transcript-small.json").write_text("[]", encoding="utf-8")


def _audio(e: Env) -> None:
    with wave.open(str(e.cdir() / "audio16k.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sources.SR)
        w.writeframes(b"\0\0" * sources.SR)


def _read_errors(e: Env) -> None:
    (e.cdir() / sources.READ_ERRORS_FILE).write_text("{}", encoding="utf-8")


def _events(e: Env) -> None:
    e.events[str(Path(SRC))][0]["end"] = 13.5


def _language(e: Env) -> None:
    e.language = "de"


TAIL_INPUTS: dict[str, Callable[[Env], None]] = {
    "source file": _rewrite_source,
    "transcript": _transcript,
    "audio": _audio,
    "read errors": _read_errors,
    "events": _events,
    "language": _language,
    "start": lambda e: e.rows[0].update(start=8.5),
    "end": lambda e: e.rows[0].update(end=11.5),
    "limit": lambda e: e.rows[0].update(max_end=11.6),
    "tail settings": lambda e: setattr(e, "tail", replace(e.tail, tail_max=6.0)),
    "event-tail settings": lambda e: setattr(
        e, "event_settings", replace(e.event_settings, window=9.0)
    ),
}


@pytest.mark.parametrize("change", TAIL_INPUTS.values(), ids=TAIL_INPUTS.keys())
def test_a_row_tail_misses_when_any_input_it_reads_changes(
    env: Env, change: Callable[[Env], None]
) -> None:
    calls = env.missed(change)
    assert calls["smart_tail"] == 1 and calls["event_tail"] == 1


def _voice(e: Env) -> None:
    path = VO.cache_path(e.file, VO.VoiceParams())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"voice")


def _speed(e: Env) -> None:
    (e.cdir() / f"telemetry-{telemetry.TelemetryParams().key()}.npz").write_bytes(b"speed")


MAP_INPUTS: dict[str, Callable[[Env], None]] = {
    "source file": _rewrite_source,
    "transcript": _transcript,
    "audio": _audio,
    "read errors": _read_errors,
    "voice grid": _voice,
    "telemetry": _speed,
    "language": _language,
    "speech settings": lambda e: setattr(e, "speech", replace(e.speech, max_extend=7.0)),
}


@pytest.mark.parametrize("change", MAP_INPUTS.values(), ids=MAP_INPUTS.keys())
def test_a_speech_map_misses_when_any_input_it_reads_changes(
    env: Env, change: Callable[[Env], None]
) -> None:
    assert env.missed(change)["build_speech_map"] == 1


def test_a_speech_map_misses_when_the_events_of_its_source_change(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The speech pass reads the project's events.json (``load_events``), not the plan's."""
    held = json.loads(json.dumps(EVENTS))
    monkeypatch.setattr(planning, "load_events", lambda project: held)

    def change(_e: Env) -> None:
        held[str(Path(SRC))][0]["end"] = 13.5

    assert env.missed(change)["build_speech_map"] == 1


def test_a_plan_from_the_memo_is_the_plan_without_it(env: Env) -> None:
    env.rows.append({"id": "c2", "source": SRC, "start": 20.0, "end": 31.0, "label": "b"})
    fresh = env.plan(memo=planning.PlanMemo())
    assert env.plan() == fresh and env.plan() == fresh  # filled, then from the memo
    assert clips.plan_edges(
        [dict(r) for r in env.rows],
        env.project,
        io_paths={SRC: env.file},
        infos={SRC: media_info(env.file, duration=60.0)},
        tail=env.tail,
        events=env.events,
        event_settings=env.event_settings,
        speech=env.speech,
    ) == clips.plan_edges(
        [dict(r) for r in env.rows],
        env.project,
        io_paths={SRC: env.file},
        infos={SRC: media_info(env.file, duration=60.0)},
        tail=env.tail,
        events=env.events,
        event_settings=env.event_settings,
        speech=env.speech,
        memo=env.memo,
    )


def test_the_memo_keeps_at_most_its_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planning, "MEMO_TAILS", 3)
    memo = planning.PlanMemo()
    for i in range(5):
        memo.put("tails", (i,), i)
    assert list(memo.tails) == [(2,), (3,), (4,)]
    assert memo.get("tails", (0,)) is planning.MEMO_MISS and memo.get("tails", (3,)) == 3
    assert list(memo.tails) == [(2,), (4,), (3,)]  # the one used last goes last


def test_every_source_is_hashed_once_per_grouped_object(monkeypatch: pytest.MonkeyPatch) -> None:
    hashed: list[Any] = []
    real = planning.digest
    monkeypatch.setattr(planning, "digest", lambda d: hashed.append(d) or real(d))
    memo = planning.PlanMemo()
    sources_ = [f"s{i}.mp4" for i in range(24)]  # more than MEMO_MAPS
    grouped = {s: [{"kind": "audio", "start": float(i)}] for i, s in enumerate(sources_)}
    first = [memo.events_digest(grouped, s) for s in sources_]
    assert [memo.events_digest(grouped, s) for s in sources_] == first and len(hashed) == 24
    other = {s: list(v) for s, v in grouped.items()}  # equal events, another object
    assert [memo.events_digest(other, s) for s in sources_] == first and len(hashed) == 48
    assert memo.events_digest(None, "s0.mp4") == real(None)
