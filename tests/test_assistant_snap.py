"""The ``snap`` op: the planned cuts of the clips move to sentence ends (a sentence's last word
and a breath, its first word less a lead breath), within ``max_move``, each moved edge sticky so
the export cuts there; never into a dialogue stretch or event, never dropping one, never into a
clip of the same source; nothing to move is an error.

The words and events are invented. Every op runs on the real :class:`edges.EdgePlanner` over a
generated 60 s video, so the planned edges are those ``clips --sequence`` exports.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from conftest import needs_ffmpeg, write
from cutpoint import sources
from cutpoint.assistant import edges, ops
from cutpoint.assistant.ops import sentence_gaps
from cutpoint.ffmpeg_utils import find_tool

LENGTH = 60.0


def word(start: float, end: float, text: str = "w") -> dict[str, Any]:
    return {"word": text, "start": start, "end": end}


def talk(stops: tuple[str, str] = ("w", "end."), pause: float = 0.3) -> list[dict[str, Any]]:
    """Twelve sentences of four 0.4 s words from 2.0 s, 0.3 s after every word (``pause`` after
    the 6th sentence): only the last word's mark (``stops[1]``) ends a sentence. A sentence ``n``
    starts at 2.0 + 2.8 n and its last word ends at 4.5 + 2.8 n, so both snaps of the gap after
    it land at 4.65 + 2.8 n (half the 0.3 s gap: 10.25, 13.05, 15.85, ...)."""
    out, t = [], 2.0
    for n in range(12):
        for k in range(4):
            out.append(word(t, t + 0.4, stops[k == 3]))
            t += 0.4 + (pause if (n, k) == (5, 3) else 0.3)
    return out


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 60 s 160x120 video; made once for the module."""
    out = tmp_path_factory.mktemp("snap") / "talk.mp4"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         f"testsrc=size=160x120:rate=10:duration={LENGTH:g}", "-f", "lavfi", "-i",
         f"sine=frequency=440:sample_rate=48000:duration={LENGTH:g}", "-af", "volume=0.02",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)],
        check=True,
    )  # fmt: skip
    out.with_name("mute.mp4").write_bytes(b"")  # a source without words (or media)
    return out


class Project:
    """A project over ``media`` with the words ``said`` (none for any other source) and the
    events.json ``events``; :meth:`snap` applies ops as the AI Chat and ``sequence apply`` do."""

    def __init__(self, home: Path, media: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.src, self.mute = str(media), str(media.with_name("mute.mp4"))
        self.said: list[dict[str, Any]] = talk()
        monkeypatch.setattr(
            sources, "source_words", lambda p, _l=None: self.said if str(p) == self.src else []
        )
        self.path = home / "projects" / "p"
        write(self.path / "highlights.json", json.dumps({"style": "action", "candidates": []}))
        self.planner = edges.EdgePlanner(self.path, resolve=Path)

    def events(self, *spans: tuple[float, float, str]) -> None:
        """Dialogue stretches (``"dialogue"``) or payoff events (``"event"``, laughter)."""
        sound = {"kind": "audio", "label": "Laughter", "confidence": 0.9}
        talking = {"kind": "text", "type": "dialogue"}
        made = [
            {"source": self.src, "start": a, "end": b, **(talking if kind == "dialogue" else sound)}
            for a, b, kind in spans
        ]
        write(self.path / "events.json", json.dumps({"events": made}))

    def row(self, rid: str, start: float, end: float, **kw: Any) -> dict[str, Any]:
        """A clip of ``media``; without its smart tail (``tail=True`` keeps it), so its planned
        end is the speech pass's, which may fall mid-sentence."""
        own = {} if kw.pop("tail", False) else {"smart_tail": False}
        return {"id": rid, "source": self.src, "start": start, "end": end, "label": rid} | own | kw

    def snap(self, rows: list[dict[str, Any]], **op: Any) -> ops.Outcome:
        durations = ops.Durations({self.src: LENGTH, self.mute: LENGTH}, lambda _p: None)
        return ops.apply_ops(rows, [{"op": "snap", **op}], [], durations, planner=self.planner)

    def edges(self, rows: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
        return self.planner.plan(rows)


@pytest.fixture
def project(home: Path, media: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    return Project(home, media, monkeypatch)


def ends(out: ops.Outcome) -> list[tuple[float, float]]:
    return [(r["start"], r["end"]) for r in out.after or []]


# -- where sentences end ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("texts", "gaps"),
    [
        (["Das", "ist", "gut.", "Wirklich?"], [(2.8, 3.0)]),  # German: the marks, not the words
        (["好。", "吗？", "对！", "啊"], [(0.4, 1.0), (1.4, 2.4), (2.8, 3.0)]),  # noqa: RUF001
        (['"Go."', "now", "「行。」", "ok"], [(0.4, 1.0), (2.8, 3.0)]),  # quotes
        (["no", "marks", "at", "all"], [(1.4, 2.4)]),  # no mark anywhere: the 1.0 s pause ends one
    ],
)
def test_a_sentence_ends_after_its_mark_or_without_any_at_a_long_pause(texts, gaps) -> None:
    """Words at 0, 1, 2.4 and 3 s, 0.4 s each (pauses of 0.6, 1.0 and 0.2 s); the silences
    before the first and after the last end a sentence too."""
    said = [word(s, s + 0.4, t) for s, t in zip((0.0, 1.0, 2.4, 3.0), texts, strict=True)]
    got = sentence_gaps(said)
    assert got[0] == (-float("inf"), 0.0) and got[-1] == (3.4, float("inf"))
    assert [(round(a, 3), round(b, 3)) for a, b in got[1:-1]] == gaps


# -- 1. a cut mid-sentence goes to the nearest sentence end ---------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize(
    "stops", [("w", "end."), ("und", "fertig!"), ("是", "好。")], ids=["en", "de", "cjk"]
)
def test_a_cut_mid_sentence_moves_to_the_nearest_sentence_end_and_stays_there(
    project: Project, stops: tuple[str, str]
) -> None:
    project.said = talk(stops)
    seq = [project.row("c", 9.5, 12.15)]
    assert project.edges(seq)["c"] == (9.55, 11.75)  # both mid-sentence
    out = project.snap(seq)
    assert out.error is None, out.error
    (row,) = out.after or []
    # the end goes 1.3 s later (13.05, not 1.5 s earlier to 10.25); the start 0.7 s later
    assert (row["start"], row["end"]) == (10.25, 13.05)
    assert row["sticky_start"] is True and row["sticky_end"] is True
    assert project.edges(out.after or [])["c"] == (10.25, 13.05)  # the export cuts there
    assert out.adjustments == [
        "Snapped 2 cuts to sentence ends: 1 clip end (1 later), 1 clip start (1 later), "
        "moved up to 1.3 s."
    ]
    assert out.diff[0]["changes"]  # the sequence changed


# -- 2. which way and how far ---------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize(
    ("op", "edge", "said"),
    [
        ({"edges": "end"}, (9.5, 13.05), "1 clip end (1 later), moved 1.3 s."),
        (
            {"edges": "end", "direction": "earlier"},
            (9.5, 10.25),
            "1 clip end (1 earlier), moved 1.5 s.",
        ),
        (
            {"edges": "start", "direction": "earlier"},
            (7.45, 12.15),
            "1 clip start (1 earlier), moved 2.1 s.",
        ),
        (
            {"max_move": 1},
            (10.25, 12.15),
            "1 clip start (1 later), moved 0.7 s; 1 had none within 1 s and stays as it was.",
        ),
    ],
)
def test_direction_and_max_move_choose_the_sentence_end(
    project: Project, op: dict[str, Any], edge: tuple[float, float], said: str
) -> None:
    out = project.snap([project.row("c", 9.5, 12.15)], **op)
    assert out.error is None, out.error
    assert ends(out) == [edge]
    assert out.adjustments[0].endswith(said)


@needs_ffmpeg
def test_no_sentence_end_in_reach_is_an_error_naming_the_reach(project: Project) -> None:
    out = project.snap([project.row("c", 9.5, 12.15)], edges="end", direction="earlier", max_move=1)
    assert out.error == (
        "op 1 (snap): no sentence end earlier within 1 s of a cut of the clips that it can move "
        "to; tell the user, or give a larger max_move"
    )


@pytest.mark.parametrize(
    ("op", "says"),
    [
        ({"to": "word"}, "to must be one of sentence_end"),
        ({"edges": "middle"}, "edges must be one of both, end, start"),
        ({"direction": "up"}, "direction must be one of nearest, later, earlier"),
        ({"max_move": 0.2}, "max_move must be 0.5 to 10 seconds (got 0.2)"),
        ({"max_move": "8"}, "max_move must be a number of seconds"),
        ({"ids": []}, "ids must be a list of moment ids in the sequence"),
        ({"ids": ["nope"]}, "not in the sequence: nope"),
    ],
)
def test_a_wrong_field_is_a_plain_sentence(op: dict[str, Any], says: str) -> None:
    row = {"id": "c", "source": "/v/a.mp4", "start": 1.0, "end": 5.0, "label": "c"}
    durations = ops.Durations({"/v/a.mp4": 10.0}, lambda _p: None)
    out = ops.apply_ops([row], [{"op": "snap", **op}], [], durations)
    assert out.error == f"op 1 (snap): {says}"


# -- 3. what is left alone ------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize(
    ("kw", "says", "noted"),
    [
        (
            {"exact": True},
            "no cut of the clips to snap; 1 exact clip left as it is",
            "1 exact clip left as it is",
        ),
        (
            {"exact": True, "piece_of": "c0"},  # a tightened piece
            "no cut of the clips to snap; 1 exact clip left as it is",
            "1 exact clip left as it is",
        ),
        (
            {"sticky_end": True},
            "no cut of the clips to snap; 1 sticky edge left where it is",
            "1 sticky edge left where it is",
        ),
        (
            {"source": "mute"},
            "the clips have no transcript, so there is no sentence end to snap to",
            "1 clip without a transcript left as it is",
        ),
    ],
)
def test_exact_pieces_sticky_edges_and_silent_sources_stay(
    project: Project, kw: dict[str, Any], says: str, noted: str
) -> None:
    if kw.get("source") == "mute":
        kw = {"source": project.mute}
    alone = project.row("c", 30.2, 33.1, **kw)  # 33.1 is inside a word
    out = project.snap([alone], edges="end")
    assert out.error == f"op 1 (snap): {says}; tell the user"
    # next to a plain clip that moves, the line counts it and its row is as it was
    plain = project.row("d", 9.5, 12.15)
    out = project.snap([alone, plain], edges="end")
    assert out.error is None and out.after is not None
    assert out.after[0] == alone and ends(out)[1] == (9.5, 13.05)
    assert out.adjustments == [
        f"Snapped 1 cut to a sentence end: 1 clip end (1 later), moved 1.3 s; {noted}."
    ]


# -- 4. dialogue stretches and events -------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("kind", ["dialogue", "event"])
def test_a_sentence_end_inside_a_dialogue_stretch_or_event_is_passed_over(
    project: Project, kind: str
) -> None:
    """The nearest end (13.05) is inside the span (and its breaths): the next one outside it
    is taken (10.25, earlier); with ``later`` the one after the span (15.85)."""
    project.events((12.8, 13.3, kind))
    seq = [project.row("c", 9.5, 12.15)]
    planned = project.edges(seq)["c"][1]
    assert planned < 12.4  # the clip ends before the span
    assert ends(project.snap(seq, edges="end")) == [(9.5, 10.25)]
    assert ends(project.snap(seq, edges="end", direction="later")) == [(9.5, 15.85)]


@needs_ffmpeg
def test_an_earlier_end_never_drops_part_of_a_dialogue_stretch(project: Project) -> None:
    """The clip plays a stretch at 10.6-11.2: moving its end back to 10.25 would cut it."""
    project.events((10.6, 11.2, "dialogue"))
    out = project.snap([project.row("c", 9.5, 12.15)], edges="end", direction="earlier")
    assert out.error is not None and "no sentence end earlier within 8 s" in out.error


# -- 5. clips of the same source ------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("exact", [False, True])
def test_an_end_never_runs_into_the_next_clip_of_its_source(project: Project, exact: bool) -> None:
    """d starts at 12.4, before the sentence end after c's planned end (13.05): c ends at the one
    before (10.25), plain d or exact."""
    seq = [project.row("c", 9.5, 12.15), project.row("d", 12.4, 20.0, exact=exact)]
    out = project.snap(seq, edges="end", ids=["c"])
    assert out.error is None, out.error
    assert ends(out)[0] == (9.5, 10.25)
    plan = project.edges(out.after or [])
    assert plan["c"][1] <= plan["d"][0]


@needs_ffmpeg
@pytest.mark.parametrize("order", [("c", "d"), ("d", "c")])
def test_two_clips_snapping_to_one_sentence_end_meet_there_without_overlap(
    project: Project, order: tuple[str, str]
) -> None:
    """c ends mid-sentence before 13.05 and d starts mid-sentence after it: both go to 13.05,
    in either order of the sequence."""
    rows = {"c": project.row("c", 9.5, 12.15), "d": project.row("d", 14.0, 20.0)}
    seq = [rows[x] for x in order]
    out = project.snap(seq, ids=["c", "d"], edges="both")
    assert out.error is None, out.error
    got = {r["id"]: (r["start"], r["end"]) for r in out.after or []}
    assert got["c"][1] == got["d"][0] == 13.05
    plan = project.edges(out.after or [])
    assert plan["c"][1] <= plan["d"][0]


# -- 6. a second snap ------------------------------------------------------------------------------


@needs_ffmpeg
def test_a_second_snap_says_every_cut_already_lands_at_a_sentence_end(project: Project) -> None:
    seq = [project.row("c", 9.5, 12.15), project.row("d", 20.0, 26.0, tail=True)]
    first = project.snap(seq)
    assert first.error is None and first.after is not None
    again = project.snap(first.after)
    assert again.error == (
        "op 1 (snap): every cut of the clips already lands at a sentence end; tell the user"
    )


# -- 7. a source without punctuation ----------------------------------------------------------------


@needs_ffmpeg
def test_without_any_mark_a_long_pause_ends_the_sentence(project: Project) -> None:
    """No word has a mark; the 1.0 s pause after 18.5 s is the only sentence end (and the
    silences around the words): the end goes there plus a breath."""
    project.said = talk(("w", "w"), pause=1.0)
    seq = [project.row("c", 14.0, 17.0, speech_aware=False)]  # planned at its own 17.0
    out = project.snap(seq, edges="end", direction="later")
    assert out.error is None, out.error
    assert ends(out) == [(14.0, 18.9)]
