"""Development check: a golden regression eval of AI Chat. It plays chat turns from
``tests/fixtures/chat_eval/cases.json`` through the real turn path of ``cutpoint ui`` (the
``/assistant/turns`` routes of :func:`cutpoint.ui.create_app`, in a FastAPI TestClient) against
small analysed fixture projects, and checks what each turn did. Not part of the package and not
run in CI: it sends the cases to real models (its unit tests use a scripted provider).

Usage::

    uv run --offline python scripts/chat_eval.py --local
    uv run --offline python scripts/chat_eval.py --local --cases "trim-*" intent --runs 3
    uv run --offline python scripts/chat_eval.py --chat --max-requests 200 --json out.json
    uv run --offline python scripts/chat_eval.py --local --projects-dir D:/cutpoint/projects
    uv run --offline python scripts/chat_eval.py --compare old.json new.json

``--local`` asks an Ollama (``--ollama-url``, default the configured one; ``--ollama-model``,
default the AI Chat model when that is an Ollama, else ``qwen3.5:9b``), with AI Chat's
``context_tokens``. ``--chat`` asks the AI Chat model of config.json as it is (a hosted one
only with the user's ``assistant-v3:`` consent there; a subscription model is refused, as
it would start the subscription proxy). ``--max-requests`` is a cap per run (x ``--runs``): the
whole evaluation stops once that many model requests were sent for each run (the intent
reader's count too), for a hosted budget.

The fixtures (``tests/fixtures/chat_eval/<name>/``) are analysis files only: highlights.json,
events.json, transcript.txt, the paraphrased transcript words (``words/source1.mp4.json``) and
``fixture.json`` (source durations and named starting sequences). The script copies them into a
work folder (``--work``, default a new temporary one) with an empty placeholder per source, puts
the words where the transcript cache keeps them and stands in for ffprobe and the audio reader,
so the export edges (Smart tails, Speech-aware cuts) and planned lengths work without the
videos; the work folder holds the projects and the cache. ``--projects-dir DIR`` runs the
cases against the real projects of ``DIR`` instead: ``--project-map FILE`` (a JSON object
``{fixture: project}``, kept out of the repository; default: the fixture's name) names the
project of each fixture, whose analysis files are copied into the work folder; its sources and
the configured cache are read as they are (reading marks the cache folders used) and nothing is
stood in for. A case whose moments are missing there is skipped.

A case (see the cases file) gives a fixture, a starting sequence (a name from ``fixture.json``
or a list of moment ids such as ``h004``), the message, optional earlier turns and the checks
in ``expect`` (:data:`CHECKS`). A case with ``xfail`` is for a feature that does not exist yet;
its reason cites the issue that tracks it (``#N``, #1478). It is reported as ``xfail`` or
``xpass`` and never counts as a failure or a regression.

It prints, per case, pass or fail with the failing checks; the pass rate per group and overall;
with ``--runs`` over 1, the cases whose result changed between runs; the median and slowest
turn; and the requests sent. ``--json`` also writes every turn's events, ops and lengths, and
per exact op whether the model sent ``exact`` or code added it (``exact_by``).
Each run also records the send-backs of its turn (``send_backs``: the check's key and the ops it
sent back), and the report says how many runs each key fired in. It records too what the intent
reader's model answered (``reader``, JSON only: per reply that
:func:`cutpoint.assistant.intent_reader.parse` was given, its ``subject`` (80 characters at
most), ``subject_is`` and ``clips``, whether it ``parsed``, and the ``by_talk`` and ``unread``
it returned; its ``settings`` as given (a list of names or a mapping of name to value, 12 at
most, strings cut to 20 characters; entries and names that are no strings are dropped, and a
value that is a list, a mapping or no finite small number is its type name; None for another
shape) and its ``other`` (a type name when
no bool), absent when the reply has none; the reading's ``flags`` (its fields that are true) and
``numbers`` (its numeric fields that are set); empty when no reader was asked, a cached
reading included, or when its reply is no JSON object). Not seen from here: a reader that failed
or timed out (its thread, left running by a timed-out turn, may add its entry to the next run's),
and the ``by_talk`` that
:class:`~cutpoint.assistant.intent_reader.IntentReader` changes after ``parse``
(``intent`` has the final one). A reading is not the same every time: between two runs of one
prompt a few cases were read differently (2 to 5 of the 132 cases then in cases.json, local
qwen3.5:9b, 2026-12-30), so a prompt's effect on readings is its difference from a same-prompt
run made beside it, not from one earlier run. ``code_built`` says whether code built the
turn's proposal from
the dialogue marks (:func:`cutpoint.assistant.dialogue_only.offer` returned true), False when
it was asked and did not, None when it was not asked (the turn failed before it), when it
raised, or when the tree has
no such function; a timed-out turn's thread may set it for the next run. ``follow_ups`` holds
one entry per answer to one of the reader's follow-up questions (``kind`` ``values``, the export
settings' values: the ``named`` asked when the function is given names, the ``given`` values
(the reply's ``values``, or the reply when it has no such key) and what was ``parsed``, each
bounded as ``settings`` is; or ``kind`` ``more``, whether a dialogue-only request asks for more:
its ``given`` (the bool, a type name for another value, None without one) and the ``parsed``
bool or None); empty when none was asked, a cached answer included, or when the tree has no such
functions. An answer that comes after its question's deadline is noted when it comes, so it may
be in the next run's list, with a ``parsed`` the turn never used. ``--without KEY``
(repeatable)
switches that send-back check off, for the forced-arm comparison: the proposal goes on as if the
check had found nothing. It is not only that check that changes: ``summary`` fires only with a
``fit_to`` send-back, so ``--without fit_to`` stops it too. The same keys name code's repairs
(``repair_*``) and the proposals code builds from a complete reading in the place of the model's
(``built_*``: the model's goes through as it gave it when switched off).
``--compare old.json new.json`` lists the cases that regressed (passed, now fail or flaky), those
fixed, and those that passed and are not in NEW (removed from the suite or not selected with
``--cases``: the report does not say which), and names a target only one report has. It exits 1
on a regression, a passed case not in NEW (also of a target not in NEW) or when the reports have
no target in common.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import fnmatch
import json
import logging
import os
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterator
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "chat_eval"
CASES_FILE = FIXTURES / "cases.json"
ANALYSIS_FILES = ("highlights.json", "events.json", "transcript.txt")
PORT = 8765
TURN_TIMEOUT_S = 900.0
POLL_S = 0.05
TARGET_TOLERANCE = 0.02  # intent target_seconds agrees within 2%, as in intent_eval
WORD_EPS = 0.05  # an edge this close to a word's start or end is not inside it
BOUND_EPS = 0.05  # starts_from: an exported edge this close past its time still holds it
OUTCOMES = ("proposal", "no_proposal", "reply_only", "any")
CASE_KEYS = {"id", "group", "fixture", "sequence", "message", "prior", "expect", "xfail", "tags"}

# -- checks -----------------------------------------------------------------------------------
# Each takes the check's value from ``expect`` and the turn's outcome (:func:`run_case`) and
# returns None when it holds, else why not.
Check = Callable[[Any, dict[str, Any]], str | None]


def _in_range(value: float, spec: Any) -> bool:
    lo, hi = (spec.get("min"), spec.get("max")) if isinstance(spec, dict) else spec
    return (lo is None or value >= lo) and (hi is None or value <= hi)


def _range_text(spec: Any) -> str:
    lo, hi = (spec.get("min"), spec.get("max")) if isinstance(spec, dict) else spec
    return f"[{'-inf' if lo is None else lo}, {'inf' if hi is None else hi}]"


def _ids(rows: list[dict[str, Any]] | None) -> list[str]:
    return [r["id"] for r in rows or []]


def removed(out: dict[str, Any]) -> list[str]:
    """Moment ids of the starting sequence the proposal leaves out."""
    if out.get("after") is None:
        return []
    kept = set(_ids(out["after"]))
    return [i for i in _ids(out["before"]) if i not in kept]


def added(out: dict[str, Any]) -> list[str]:
    before = set(_ids(out["before"]))
    return [i for i in _ids(out.get("after")) if i not in before]


def picked(out: dict[str, Any]) -> set[str]:
    """Moments the turn pointed at: shown, or added by the proposal."""
    shown = {i for e in out["events"] if e.get("kind") == "show" for i in e.get("ids") or []}
    return shown | set(added(out))


def text_of(out: dict[str, Any]) -> str:
    """The reply and proposal summaries the user reads."""
    parts = [
        e.get("text") or e.get("summary") or ""
        for e in out["events"]
        if e.get("kind") in ("reply", "proposal")
    ]
    return "\n".join(parts)


def ops_of(out: dict[str, Any]) -> list[str]:
    return [o.get("op", "") for o in (out.get("proposal") or {}).get("ops") or []]


def check_outcome(want: str, out: dict[str, Any]) -> str | None:
    has_prop = out.get("proposal") is not None
    has_reply = any(e.get("kind") == "reply" for e in out["events"])
    if want == "proposal" and not has_prop:
        return "no proposal"
    if want in ("no_proposal", "reply_only") and has_prop:
        return f"proposed: {out['proposal'].get('summary', '')[:120]}"
    if want == "reply_only" and not has_reply:
        return "no reply"
    return None


def check_ops_required(want: list[str], out: dict[str, Any]) -> str | None:
    missing = [o for o in want if o not in ops_of(out)]
    return f"ops {ops_of(out)} lack {missing}" if missing else None


def check_ops_forbidden(want: list[str], out: dict[str, Any]) -> str | None:
    bad = sorted({o for o in ops_of(out) if o in want})
    return f"ops include {bad}" if bad else None


# set_output fields whose false changes nothing where a proposal's output is applied: the Export
# panel's defaults for them are off (OPT_DEFAULTS in web/app.js). Not loudnorm: its default is on.
NO_OP_WHEN_FALSE = ("vertical", "captions")


def check_output_is(want: dict[str, Any], out: dict[str, Any]) -> str | None:
    """The proposal's set_output op sets each field of ``want`` to its value and no other field
    (#1385): a model copying the rule's ``"vertical": true`` example into another request fails.
    A field not asked for passes only when it changes nothing (#2278): a false of a field of
    :data:`NO_OP_WHEN_FALSE`, as ``"vertical": false``. That holds with the Export panel at its
    defaults, which is how a run plays: where the user or an earlier turn switched the field on,
    the false switches it off, so a runner with several turns has to revisit this."""
    ops = (out.get("proposal") or {}).get("ops") or []
    got = next((o for o in ops if isinstance(o, dict) and o.get("op") == "set_output"), None)
    if got is None:
        return "no set_output op"
    off = [f"{k}={got.get(k)!r}" for k, v in want.items() if got.get(k) != v]
    off += [
        f"{k}={got[k]!r} (not asked)"
        for k in sorted(set(got) - {"op"} - set(want))
        if not (k in NO_OP_WHEN_FALSE and got[k] is False)
    ]
    return f"set_output {', '.join(off)}" if off else None


def check_unchanged(want: list[str], out: dict[str, Any]) -> str | None:
    """Each moment of ``want`` is still in the sequence with its range as it was."""
    if out.get("after") is None:
        return "no proposal"
    was = {r["id"]: (r["start"], r["end"]) for r in out["before"]}
    now = {r["id"]: (r["start"], r["end"]) for r in out["after"]}
    changed = [i for i in want if now.get(i) != was.get(i)]
    return f"{changed} changed" if changed else None


def check_remove(want: list[str], out: dict[str, Any]) -> str | None:
    gone = removed(out)
    missing = [i for i in want if i not in gone]
    return f"{missing} not removed (removed {gone})" if missing else None


def check_keep(want: list[str], out: dict[str, Any]) -> str | None:
    gone = [i for i in want if i in removed(out)]
    return f"{gone} removed" if gone else None


def check_removed_count(want: Any, out: dict[str, Any]) -> str | None:
    n = len(removed(out))
    return None if _in_range(n, want) else f"{n} removed, want {_range_text(want)}"


def check_remove_label(want: str, out: dict[str, Any]) -> str | None:
    gone = removed(out)
    labels = {r["id"]: r.get("label") or "" for r in out["before"]}
    if not gone:
        return "nothing removed"
    off = [f"{i} {labels[i]!r}" for i in gone if not re.search(want, labels[i], re.I)]
    return f"removed {off}, labels do not match /{want}/" if off else None


def check_remove_position(want: int, out: dict[str, Any]) -> str | None:
    rows = out["before"]
    if not 1 <= want <= len(rows):
        return f"the sequence has no clip {want}"
    gone = removed(out)
    target = rows[want - 1]["id"]
    if target not in gone:
        return f"clip {want} ({target}) not removed (removed {gone})"
    return None if gone == [target] else f"removed more than clip {want}: {gone}"


def check_picked_any(want: list[str], out: dict[str, Any]) -> str | None:
    got = picked(out)
    return None if got & set(want) else f"none of {want} shown or added (got {sorted(got)})"


def check_picked_none(want: list[str], out: dict[str, Any]) -> str | None:
    bad = sorted(picked(out) & set(want))
    return f"{bad} shown or added" if bad else None


def check_added_count(want: Any, out: dict[str, Any]) -> str | None:
    n = len(added(out))
    return None if _in_range(n, want) else f"{n} added, want {_range_text(want)}"


def check_added_only(want: list[str], out: dict[str, Any]) -> str | None:
    bad = [i for i in added(out) if i not in want]
    return f"added {bad}, want only from {want}" if bad else None


def check_first(want: list[str], out: dict[str, Any]) -> str | None:
    got = _ids(out.get("after") if out.get("after") is not None else out["before"])
    return None if got[: len(want)] == want else f"starts with {got[: len(want)]}, want {want}"


def check_order_is(want: list[str], out: dict[str, Any]) -> str | None:
    got = _ids(out.get("after") if out.get("after") is not None else out["before"])
    return None if got == want else f"order {got}"


def check_length_after(want: Any, out: dict[str, Any]) -> str | None:
    n = out["after_length"]
    return None if _in_range(n, want) else f"planned {n:.1f}s, want {_range_text(want)}"


def check_length_delta(want: Any, out: dict[str, Any]) -> str | None:
    d = out["after_length"] - out["before_length"]
    return None if _in_range(d, want) else f"length changed {d:+.1f}s, want {_range_text(want)}"


def check_cut_range_at(want: dict[str, Any], out: dict[str, Any]) -> str | None:
    """The proposal has a ``cut_range`` op whose ``edit_from`` is within ``tolerance`` (default
    3 s) of ``want["edit_from"]``, a time of the edited video: a model that cuts at the words'
    source time in a reordered sequence misses it."""
    ops = (out.get("proposal") or {}).get("ops") or []
    froms = [o.get("edit_from") for o in ops if isinstance(o, dict) and o.get("op") == "cut_range"]
    if not froms:
        return "no cut_range op"
    at, tol = float(want["edit_from"]), float(want.get("tolerance", 3.0))
    near = any(isinstance(f, (int, float)) and abs(f - at) <= tol for f in froms)
    return None if near else f"cut_range edit_from {froms}, want {at:g} +/- {tol:g}"


def check_exact_ops(want: list[str], out: dict[str, Any]) -> str | None:
    """The proposal has each op of ``want`` with ``"exact": true`` (sent by the model or set by
    code on a find_words edge): a cut at the words that the export would move fails."""
    ops = [o for o in (out.get("proposal") or {}).get("ops") or [] if isinstance(o, dict)]
    plain = [w for w in want if not any(o.get("op") == w and o.get("exact") is True for o in ops)]
    return f"no exact {plain} in ops {ops_of(out)}" if plain else None


def check_changes_within(want: dict[str, Any], out: dict[str, Any]) -> str | None:
    """Every clip removed or shortened lies in the first (``from: start``) or last
    (``from: end``) ``seconds`` of the starting sequence as exported (``tolerance``, default
    10 s); at least one is."""
    if out.get("after") is None:
        return "no proposal"
    window = float(want["seconds"]) + float(want.get("tolerance", 10.0))
    edges, after = out["before_edges"], out.get("after_edges") or {}
    total = out["before_length"]
    t = 0.0
    changed, outside = [], []
    kept = set(_ids(out.get("after")))
    for r in out["before"]:
        a, b = edges.get(r["id"], (r["start"], r["end"]))
        span = (t, t + b - a)
        t = span[1]
        if r["id"] in kept:
            na, nb = after.get(r["id"], (a, b))
            if nb - na >= b - a - 0.5:
                continue
        changed.append(r["id"])
        near = (
            span[0] < window if want.get("from", "start") == "start" else total - span[1] < window
        )
        if not near:
            outside.append(r["id"])
    if not changed:
        return "nothing removed or shortened"
    return f"{outside} changed outside the {want.get('from', 'start')} window" if outside else None


def check_starts_from(want: dict[str, Any], out: dict[str, Any]) -> str | None:
    """Each moment of ``want`` in the edit (the proposal's, else the starting sequence) starts
    as exported no earlier than its time (within :data:`BOUND_EPS`); a ``[from, to]`` pair
    (``null`` for no bound) also ends no later than ``to``. As exported: the planned edges
    (``after_edges``, :meth:`cutpoint.assistant.edges.EdgePlanner.plan`, which holds a row of a
    moment trimmed for an ad to its ``min_start`` / ``max_end``), not the saved row, whose
    start an ``add`` with times may leave inside the ad (#1862). A moment not in the edit
    passes; a piece a range op cut with a new id is not one of its rows. It reads no ``exact`` or
    sticky flag: an edge the user asked for inside the bound fails it too, so do not use it in a
    case whose message asks for such a cut."""
    rows = out["after"] if out.get("after") is not None else out["before"]
    edges = (out.get("after_edges") if out.get("after") is not None else out["before_edges"]) or {}
    by_id = {r["id"]: r for r in rows}  # the edges are planned per id: one check per id
    off = []
    for mid, bound in want.items():
        if mid not in by_id:
            continue
        lo, hi = bound if isinstance(bound, list) else (bound, None)
        a, b = edges.get(mid, (by_id[mid]["start"], by_id[mid]["end"]))  # unplanned: as saved
        if lo is not None and a < lo - BOUND_EPS:
            off.append(f"{mid} starts at {a:.2f}, before {lo:g}")
        if hi is not None and b > hi + BOUND_EPS:
            off.append(f"{mid} ends at {b:.2f}, after {hi:g}")
    return "; ".join(off) if off else None


def mid_word_cuts(out: dict[str, Any]) -> list[str]:
    """``id@time`` of the exported edges (of rows not marked exact) that fall inside a word."""
    rows = out["after"] if out.get("after") is not None else out["before"]
    edges = out.get("after_edges") if out.get("after") is not None else out["before_edges"]
    words = out.get("words") or {}
    bad = []
    for r in rows:
        if r.get("exact"):
            continue
        for t in (edges or {}).get(r["id"], (r["start"], r["end"])):
            for w in words.get(r.get("source"), []):
                if w["start"] + WORD_EPS < t < w["end"] - WORD_EPS:
                    bad.append(f"{r['id']}@{t:.2f} in {w.get('word', '').strip()!r}")
                    break
    return bad


def check_no_mid_word(want: bool, out: dict[str, Any]) -> str | None:
    if not want:
        return None
    if not out.get("words"):
        return "no transcript words to check against"
    bad = mid_word_cuts(out)
    return f"cuts inside words: {bad[:5]}" if bad else None


def off_sentence_cuts(out: dict[str, Any]) -> list[str]:
    """``id@time`` of the exported edges (the ones :func:`mid_word_cuts` reads: of rows not
    marked exact, whose source has words) that do not lie in a sentence-end gap as the snap op
    finds them (:func:`cutpoint.assistant.ops.sentence_gaps`: after a word ending a sentence,
    before the first word and after the last; the 0.7 s pause only in a source with no
    sentence marks), or that lie inside a word."""
    from cutpoint.assistant.ops import sentence_gaps  # noqa: PLC0415
    from cutpoint.boundaries import EPS  # noqa: PLC0415

    rows = out["after"] if out.get("after") is not None else out["before"]
    edges = out.get("after_edges") if out.get("after") is not None else out["before_edges"]
    words = out.get("words") or {}
    gaps = {src: sentence_gaps(said) for src, said in words.items()}
    bad = []
    for r in rows:
        said = words.get(r.get("source")) or []
        if r.get("exact") or not said:
            continue
        for t in (edges or {}).get(r["id"], (r["start"], r["end"])):
            inside = any(w["start"] + WORD_EPS < t < w["end"] - WORD_EPS for w in said)
            if inside or not any(a - EPS <= t <= b + EPS for a, b in gaps[r.get("source")]):
                bad.append(f"{r['id']}@{t:.2f}")
    return bad


def check_ends_at_sentence(want: bool, out: dict[str, Any]) -> str | None:
    if not want:
        return None
    if not any((out.get("words") or {}).values()):  # run_case gives {source: []} without words
        return "no transcript words to check against"
    bad = off_sentence_cuts(out)
    return f"cuts not at a sentence end: {bad[:5]}" if bad else None


def check_reply_match(want: str, out: dict[str, Any]) -> str | None:
    return None if re.search(want, text_of(out), re.I | re.S) else f"reply does not match /{want}/"


def check_answer_match(want: str, out: dict[str, Any]) -> str | None:
    """A reply line matches: the reply, or the answer shown above a proposal; not the proposal's
    summary, which names the clips whatever the model says."""
    said = "\n".join(e.get("text") or "" for e in out["events"] if e.get("kind") == "reply")
    return None if re.search(want, said, re.I | re.S) else f"no reply line matches /{want}/"


def check_any_of(want: list[dict[str, Any]], out: dict[str, Any]) -> str | None:
    """One of the groups of checks passes (each group is an ``expect`` dict, all of its checks
    must pass); the reasons of every group when none does."""
    why = []
    for group in want:
        failed = {k: r for k, r in _run(group, out).items() if r}
        if not failed:
            return None
        why.append("; ".join(f"{k}: {r}" for k, r in failed.items()))
    return "no alternative passes: " + " | ".join(why)


def check_reply_forbid(want: str, out: dict[str, Any]) -> str | None:
    m = re.search(want, text_of(out), re.I | re.S)
    return f"reply says {m.group(0)!r}" if m else None


def _tool_events(out: dict[str, Any]) -> list[dict[str, Any]]:
    """The turn's tool calls; a ranking card is a ``preview_ranking`` call that showed one."""
    return [
        {**e, "kind": "tool", "name": "preview_ranking"} if e.get("kind") == "ranking" else e
        for e in out["events"]
        if e.get("kind") in ("tool", "ranking")
    ]


def _tool_matches(spec: dict[str, Any], event: dict[str, Any]) -> bool:
    return all(event.get(k) == v for k, v in spec.items())


def check_tools_required(want: list[dict[str, Any]], out: dict[str, Any]) -> str | None:
    missing = [s for s in want if not any(_tool_matches(s, e) for e in _tool_events(out))]
    return f"no tool call like {missing}" if missing else None


def check_tools_forbidden(want: list[str], out: dict[str, Any]) -> str | None:
    used = sorted({e.get("name") for e in _tool_events(out)} & set(want))
    return f"called {used}" if used else None


def check_max_send_backs(want: int, out: dict[str, Any]) -> str | None:
    n = sum(1 for e in out["events"] if e.get("kind") == "rejected")
    return None if n <= want else f"{n} proposals sent back"


def check_intent(want: dict[str, Any], out: dict[str, Any]) -> str | None:
    got = out.get("intent") or {}
    off = []
    for k, v in want.items():
        g = got.get(k)
        if k == "target_seconds" and v is not None and g is not None:
            if abs(g - v) > TARGET_TOLERANCE * v:
                off.append(f"{k}={g}")
        elif g != v:
            off.append(f"{k}={g!r}")
    return f"intent {', '.join(off)}" if off else None


def check_max_requests(want: int, out: dict[str, Any]) -> str | None:
    return None if out["requests"] <= want else f"{out['requests']} requests"


CLOSINGS = ("only_removals", "rest_not_done")


def check_closing(want: str, out: dict[str, Any]) -> str | None:
    """The proposal's summary holds the closing sentence ``want`` names (the constant of
    :mod:`cutpoint.assistant.dialogue_only` named ``want.upper()``) and not the other one.
    Neither sentence passes unless code built the proposal (``code_built`` true); no proposal
    passes."""
    prop = out.get("proposal")
    if prop is None:
        return None
    try:
        from cutpoint.assistant import dialogue_only  # noqa: PLC0415
    except ImportError:
        dialogue_only = None
    sentences = {k: getattr(dialogue_only, k.upper(), None) for k in CLOSINGS}
    missing = [k.upper() for k, s in sentences.items() if not isinstance(s, str)]
    if missing:
        return f"no dialogue_only.{' or dialogue_only.'.join(missing)} in this tree"
    summary = prop.get("summary") or ""
    other = next(k for k in CLOSINGS if k != want)
    if sentences[other] in summary:
        return f"summary has the {other} sentence, wanted {want}"
    if sentences[want] in summary:
        return None
    if out.get("code_built") is True:
        return "code built the proposal without its closing sentence"
    return None


CHECKS: dict[str, Check] = {
    "outcome": check_outcome,
    "ops_required": check_ops_required,
    "ops_forbidden": check_ops_forbidden,
    "output_is": check_output_is,
    "unchanged": check_unchanged,
    "remove": check_remove,
    "keep": check_keep,
    "removed_count": check_removed_count,
    "remove_label": check_remove_label,
    "remove_position": check_remove_position,
    "picked_any": check_picked_any,
    "picked_none": check_picked_none,
    "added_count": check_added_count,
    "added_only": check_added_only,
    "first": check_first,
    "order_is": check_order_is,
    "length_after": check_length_after,
    "length_delta": check_length_delta,
    "cut_range_at": check_cut_range_at,
    "exact_ops": check_exact_ops,
    "changes_within": check_changes_within,
    "starts_from": check_starts_from,
    "no_mid_word": check_no_mid_word,
    "ends_at_sentence": check_ends_at_sentence,
    "reply_match": check_reply_match,
    "answer_match": check_answer_match,
    "reply_forbid": check_reply_forbid,
    "tools_required": check_tools_required,
    "tools_forbidden": check_tools_forbidden,
    "max_send_backs": check_max_send_backs,
    "intent": check_intent,
    "any_of": check_any_of,
    "max_requests": check_max_requests,
    "closing": check_closing,
}


def evaluate(expect: dict[str, Any], out: dict[str, Any]) -> dict[str, str | None]:
    """``{check: None or why it failed}``; ``turn`` (the turn finished without an error) is
    always checked first."""
    if out["status"] != "done" or out.get("error"):
        return {"turn": f"{out['status']}: {out.get('error') or ''}".strip()}
    return {"turn": None, **_run(expect, out)}


def _run(expect: dict[str, Any], out: dict[str, Any]) -> dict[str, str | None]:
    return {k: CHECKS[k](v, out) for k, v in expect.items()}


# -- cases ------------------------------------------------------------------------------------
def fixture_meta(name: str, fixtures: Path = FIXTURES) -> dict[str, Any]:
    return json.loads((fixtures / name / "fixture.json").read_text("utf-8"))


def fixture_ids(name: str, fixtures: Path = FIXTURES) -> list[str]:
    hl = json.loads((fixtures / name / "highlights.json").read_text("utf-8"))
    return [c["id"] for c in hl["candidates"]]


def sequence_of(case: dict[str, Any], meta: dict[str, Any]) -> list[Any]:
    seq = case["sequence"]
    return list(meta["sequences"][seq]) if isinstance(seq, str) else list(seq)


RANGE_CHECKS = ("removed_count", "added_count", "length_after", "length_delta")  # _in_range's


def _number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _pair(v: Any) -> bool:
    """``v`` is ``[n, n]``, ``null`` for no bound, with at least one bound."""
    return (
        isinstance(v, list)
        and len(v) == 2
        and all(x is None or _number(x) for x in v)
        and any(x is not None for x in v)
    )


def _range_spec(v: Any) -> bool:
    """``v`` is a range :func:`_in_range` reads: ``{"min": n, "max": n}`` (either left out) or
    ``[min, max]``; a bare number is not one."""
    if isinstance(v, dict):
        return set(v) <= {"min", "max"} and _pair([v.get("min"), v.get("max")])
    return _pair(v)


def _validate_expect(cid: str, expect: dict[str, Any], ids: set[str]) -> list[str]:
    """What is wrong with the checks of ``expect`` (a case's, or a group of its ``any_of``)."""
    errs: list[str] = []
    for k, v in expect.items():
        if k not in CHECKS:
            errs.append(f"{cid}: unknown check {k!r}")
        elif k == "outcome" and v not in OUTCOMES:
            errs.append(f"{cid}: outcome must be one of {OUTCOMES}")
        elif k in RANGE_CHECKS and not _range_spec(v):
            errs.append(f"{cid}: {k} must be a range: {{min, max}} or [min, max] (null: no bound)")
        elif k == "starts_from":
            if not isinstance(v, dict) or not v:
                errs.append(f"{cid}: starts_from must map moment ids to times")
                continue
            errs += [f"{cid}: starts_from names unknown moment {i!r}" for i in v if i not in ids]
            errs += [
                f"{cid}: starts_from {i} must be a time or [from, to] (null: no bound)"
                for i, t in v.items()
                if not (_number(t) or _pair(t))
            ]
        elif k in (
            "remove",
            "keep",
            "picked_any",
            "picked_none",
            "added_only",
            "first",
            "order_is",
        ):
            errs += [f"{cid}: {k} names unknown moment {i!r}" for i in v if i not in ids]
        elif k == "closing" and v not in CLOSINGS:
            errs.append(f"{cid}: closing must be one of {CLOSINGS}")
        elif k == "output_is" and (not isinstance(v, dict) or not v):
            errs.append(f"{cid}: output_is must name set_output fields and their values")
        elif k in ("reply_match", "answer_match", "reply_forbid", "remove_label"):
            try:
                re.compile(v)
            except re.error as err:
                errs.append(f"{cid}: {k} is not a valid pattern: {err}")
        elif k == "any_of":
            if not isinstance(v, list) or not v or not all(isinstance(g, dict) and g for g in v):
                errs.append(f"{cid}: any_of must be a list of groups of checks")
            else:
                for g in v:
                    errs += _validate_expect(cid, g, ids)
    return errs


def validate_case(case: Any, fixtures: Path = FIXTURES) -> list[str]:
    """What is wrong with ``case``; empty when it is valid."""
    if not isinstance(case, dict):
        return ["not an object"]
    cid = case.get("id", "?")
    errs = [f"{cid}: unknown key {k!r}" for k in case if k not in CASE_KEYS]
    for k in ("id", "group", "fixture", "message"):
        if not isinstance(case.get(k), str) or not case[k].strip():
            errs.append(f"{cid}: {k} must be text")
    if errs:
        return errs
    if not (fixtures / case["fixture"] / "fixture.json").is_file():
        return [f"{cid}: no fixture {case['fixture']!r}"]
    meta = fixture_meta(case["fixture"], fixtures)
    ids = set(fixture_ids(case["fixture"], fixtures))
    seq = case.get("sequence")
    if isinstance(seq, str):
        if seq not in meta.get("sequences", {}):
            errs.append(f"{cid}: no sequence {seq!r} in {case['fixture']}")
            seq = []
        else:
            seq = meta["sequences"][seq]
    if not isinstance(seq, list):
        errs.append(f"{cid}: sequence must be a name or a list of moment ids")
        seq = []
    for row in seq:
        rid = row.get("id") if isinstance(row, dict) else row
        if rid not in ids:
            errs.append(f"{cid}: sequence names unknown moment {rid!r}")
    for p in case.get("prior") or []:
        if not (isinstance(p, dict) and isinstance(p.get("user"), str)):
            errs.append(f"{cid}: prior turns need user (and reply) text")
    expect = case.get("expect")
    if not isinstance(expect, dict) or not expect:
        errs.append(f"{cid}: expect must name at least one check")
        expect = {}
    errs += _validate_expect(cid, expect, ids)
    if "xfail" in case and not (isinstance(case["xfail"], str) and case["xfail"]):
        errs.append(f"{cid}: xfail must give the reason")
    elif "xfail" in case and not re.search(r"#\d+", case["xfail"]):
        errs.append(f"{cid}: xfail must cite the issue that tracks it (#N)")
    return errs


def load_cases(path: Path = CASES_FILE, fixtures: Path = FIXTURES) -> list[dict[str, Any]]:
    """The cases of ``path``, checked; ValueError lists every problem."""
    data = json.loads(path.read_text("utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    errs = [e for c in cases for e in validate_case(c, fixtures)]
    seen: set[str] = set()
    for c in cases:
        if c.get("id") in seen:
            errs.append(f"{c['id']}: duplicate id")
        seen.add(c.get("id"))
    if errs:
        raise ValueError("invalid cases:\n  " + "\n  ".join(errs))
    return cases


def select(cases: list[dict[str, Any]], patterns: list[str] | None) -> list[dict[str, Any]]:
    """The cases whose id, group or a tag matches one of ``patterns`` (globs); all without."""
    if not patterns:
        return cases
    pats = [p for arg in patterns for p in re.split(r"[,\s]+", arg) if p]

    def hit(c: dict[str, Any]) -> bool:
        names = [c["id"], c["group"], *(c.get("tags") or [])]
        return any(fnmatch.fnmatchcase(n, p) for n in names for p in pats)

    return [c for c in cases if hit(c)]


# -- staging -----------------------------------------------------------------------------------
def media_dir(work: Path) -> Path:
    return work / "media"


def stage_fixture(
    name: str, work: Path, fixtures: Path = FIXTURES, durations: dict[str, float] | None = None
) -> Path:
    """Copy fixture ``name`` into the projects folder (``CUTPOINT_PROJECTS_DIR``) with its
    sources at placeholder files under ``work/media/<name>/``, and its words where the
    transcript cache keeps them; ``durations`` gets the placeholders' durations. Returns the
    project folder."""
    from cutpoint import cache  # noqa: PLC0415
    from cutpoint.config import get_config  # noqa: PLC0415

    src_dir = fixtures / name
    meta = fixture_meta(name, fixtures)
    media = (work / "media" / name).resolve()
    media.mkdir(parents=True, exist_ok=True)
    real = {f: str(media / f).replace("\\", "/") for f in meta["sources"]}
    p = get_config().projects_dir / name
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    for f, path in real.items():
        Path(path).write_bytes(b"")
        if durations is not None:
            durations[path_key(path)] = float(meta["sources"][f])
    hl = json.loads((src_dir / "highlights.json").read_text("utf-8"))
    for s in hl.get("sources") or []:
        s["path"] = real.get(s["path"], s["path"])
    for c in hl.get("candidates") or []:
        c["source"] = real.get(c["source"], c["source"])
    hl["settings"]["inputs"] = [real.get(i, i) for i in hl["settings"].get("inputs") or []]
    (p / "highlights.json").write_text(json.dumps(hl, ensure_ascii=False), "utf-8")
    ev = json.loads((src_dir / "events.json").read_text("utf-8"))
    for e in [*(ev.get("events") or []), *(ev.get("windows") or [])]:
        e["source"] = real.get(e.get("source"), e.get("source"))
    ev["sources"] = [real.get(s, s) for s in ev.get("sources") or []]
    ev["stats"] = {
        k: {real.get(f, f): v for f, v in s.items()} for k, s in (ev.get("stats") or {}).items()
    }
    (p / "events.json").write_text(json.dumps(ev, ensure_ascii=False), "utf-8")
    text = (src_dir / "transcript.txt").read_text("utf-8")
    for f, path in real.items():
        text = text.replace(f"# {f}\n", f"# {path}\n")
    (p / "transcript.txt").write_text(text, "utf-8")
    for f, path in real.items():
        words = src_dir / "words" / f"{f}.json"
        if words.is_file():
            shutil.copyfile(words, cache.source_dir(Path(path)) / "transcript-medium.json")
    return p


def stage_project(name: str, real_projects: Path) -> Path:
    """Copy the analysis files of the real project ``real_projects/name`` (its UI meta too)
    into the projects folder; its sources and caches stay where they are."""
    from cutpoint.config import get_config  # noqa: PLC0415

    src = real_projects / name
    if not (src / "highlights.json").is_file():
        raise FileNotFoundError(f"no analysed project {name!r} in {real_projects}")
    p = get_config().projects_dir / name
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    for f in ANALYSIS_FILES:
        if (src / f).is_file():
            shutil.copyfile(src / f, p / f)
    if (src / "ui" / "meta.json").is_file():
        (p / "ui").mkdir()
        shutil.copyfile(src / "ui" / "meta.json", p / "ui" / "meta.json")
    return p


@contextlib.contextmanager
def patched(*items: tuple[Any, str, Any]) -> Iterator[None]:
    """Set each ``(object, attribute, value)`` and put them all back afterwards."""
    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in items]
    try:
        for obj, name, value in items:
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, value in reversed(saved):
            setattr(obj, name, value)


def path_key(path: Any) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def fake_probe(durations: dict[str, float]) -> Callable[[Path], Any]:
    """An ffprobe stand-in: a 1080p60 H.264 file with stereo AAC of the fixture's duration
    (``durations``: by :func:`path_key` of the staged placeholder)."""
    from fractions import Fraction  # noqa: PLC0415

    from cutpoint.ffmpeg_utils import MediaInfo  # noqa: PLC0415

    def probe(path: Path) -> MediaInfo:
        d = durations[path_key(path)]
        return MediaInfo(
            Path(path), d, d, 1920, 1080, Fraction(60), "yuv420p", "h264", 1, "aac", 48000, 2, d
        )

    return probe


def speech_audio() -> Callable[[Path, Any, float, float], tuple[Any, float]]:
    """The audio reader's stand-in (the placeholders have no audio): a 220 Hz tone while the
    transcript has a word, silence between words, so the speech pass hears what it reads."""
    import numpy as np  # noqa: PLC0415

    from cutpoint import sources  # noqa: PLC0415

    rate = 16000
    words: dict[str, list[dict[str, Any]]] = {}

    def audio(src: Path, info: Any, t0: float, t1: float) -> tuple[Any, float]:
        key = path_key(src)
        if key not in words:
            words[key] = sources.source_words(Path(src)) or []
        out = np.zeros(max(0, int((t1 - t0) * rate)), dtype=np.float32)
        for w in words[key]:
            a, b = max(w["start"], t0), min(w["end"], t1)
            if b > a:
                i, j = int((a - t0) * rate), int((b - t0) * rate)
                out[i:j] = 0.3 * np.sin(2 * np.pi * 220 * np.arange(i, j) / rate)
        return out, t0

    return audio


def fixture_stubs(durations: dict[str, float]) -> contextlib.AbstractContextManager[None]:
    """What the fixtures stand in for: ffprobe, the audio reader (:func:`speech_audio`) and
    the frame viewer (no frames to show)."""
    from cutpoint import sources  # noqa: PLC0415
    from cutpoint.assistant import edges, watch  # noqa: PLC0415

    return patched(
        (edges, "probe", fake_probe(durations)),
        (sources, "audio_window", speech_audio()),
        (watch, "takes_images", lambda provider, caps: False),
    )


# -- providers -------------------------------------------------------------------------------
class Budget:
    """Counts the model requests of a run; ``per_run`` (None: no cap) is the cap of one run, and
    the evaluation stops at ``per_run`` x ``runs``."""

    def __init__(self, per_run: int | None = None, runs: int = 1) -> None:
        self.per_run, self.runs = per_run, runs
        self.cap = None if per_run is None else per_run * runs
        self.total = 0
        self.turn = 0
        self.refused = False  # a request was refused at the cap during the current case
        self.sent: list[Any] = []  # the ops of each propose_edit call of the current case

    def spent(self) -> bool:
        return self.cap is not None and self.total >= self.cap


def counted(provider: Any, budget: Budget) -> Any:
    """``provider`` with its ``chat`` counted against ``budget`` (wrapped on the instance, so
    the provider keeps its type for the consent and capability checks)."""
    from cutpoint.assistant.providers import ProviderError  # noqa: PLC0415

    inner = provider.chat

    def chat(*args: Any, **kwargs: Any) -> Any:
        if budget.spent():
            budget.refused = True
            raise ProviderError(
                f"--max-requests {budget.per_run} x {budget.runs} runs ({budget.cap}) reached"
            )
        budget.total += 1
        budget.turn += 1
        reply = inner(*args, **kwargs)
        for c in getattr(reply, "tool_calls", None) or []:
            if c.name == "propose_edit":
                budget.sent.append(c.arguments.get("ops"))
        return reply

    provider.chat = chat
    return provider


def local_provider(url: str | None, model: str | None) -> Any:
    """An Ollama with AI Chat's context size (and its model, when AI Chat is an Ollama)."""
    from cutpoint.assistant import providers  # noqa: PLC0415
    from cutpoint.config import AssistantSettings, get_config  # noqa: PLC0415

    chat = get_config().assistant
    own = chat.provider == "ollama"
    settings = AssistantSettings(
        "ollama",
        model or (chat.model if own else "") or providers.DEFAULT_OLLAMA_MODEL,
        url or (chat.url if own else ""),
        chat.context_tokens if own else 0,
    )
    return providers.make(settings)


def chat_provider() -> Any:
    """The AI Chat model of config.json; a hosted one only with the user's consent, and no
    subscription model (it would start the subscription proxy of the real home)."""
    from cutpoint.assistant import providers  # noqa: PLC0415
    from cutpoint.config import get_config  # noqa: PLC0415

    settings = get_config().assistant
    provider = providers.make(settings)
    if providers.is_subscription(provider):
        raise ValueError("subscription models are not supported by --chat; use an API-key provider")
    key = providers.consent_key(provider)
    if key is not None and key not in settings.consent:
        raise ValueError(f"{provider.name} has no consent ({key}); allow it in the AI Chat tab")
    return provider


# -- running ------------------------------------------------------------------------------------
def _plain(obj: Any) -> Any:
    return asdict(obj) if is_dataclass(obj) and not isinstance(obj, type) else obj


def _cut(value: str, size: int) -> str:
    return value[:size].encode("utf-8", "replace").decode("utf-8")  # no lone surrogate


def _kept(value: Any) -> Any:
    if isinstance(value, str):
        return _cut(value, 20)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and -1e15 < value < 1e15:  # no NaN, inf or huge int
        return value
    return type(value).__name__


def _cut_listing(listing: Any) -> Any:
    """A reply's ``settings`` (or ``values``) bounded: a list's strings or a mapping's string
    keys, up to 12, each cut to 20 characters; None for any other shape."""
    if isinstance(listing, list):
        return [_cut(s, 20) for s in listing if isinstance(s, str)][:12]
    if isinstance(listing, dict):
        items = [(k, v) for k, v in listing.items() if isinstance(k, str)][:12]
        return {_cut(k, 20): _kept(v) for k, v in items}
    return None


def read_note(reply: dict[str, Any], found: Any) -> dict[str, Any]:
    """What to keep of an intent reader's ``reply`` and its :func:`parse` result ``found`` (None
    for a reply it does not take): the short fields that say what was read, no other text.
    ``settings`` as the reply gave them, a list (an older tree) or a mapping, bounded; ``other``
    only when the reply has it; ``flags`` and ``numbers`` the true and numeric fields of
    ``found``, by name, whatever fields its tree has."""

    def short(name: str, size: int) -> str | None:
        value = reply.get(name)
        return _cut(value, size) if isinstance(value, str) else None

    settings = _cut_listing(reply.get("settings"))
    values = (
        {f.name: getattr(found, f.name, None) for f in fields(found)}
        if is_dataclass(found) and not isinstance(found, type)
        else {}
    )
    note = {
        "subject": short("subject", 80),
        "subject_is": short("subject_is", 20),
        "clips": short("clips", 20),
        "parsed": found is not None,
        "by_talk": getattr(found, "by_talk", None),
        "unread": list(getattr(found, "unread", ())),
        "settings": settings,
        "flags": sorted(k for k, v in values.items() if v is True),
        "numbers": {
            k: v
            for k, v in values.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        },
    }
    if "other" in reply:
        other = reply["other"]
        note["other"] = other if isinstance(other, bool) else type(other).__name__
    return note


def _row(seg: dict[str, Any], cli: dict[str, str]) -> dict[str, Any]:
    return {
        "id": cli.get(seg["id"], seg["id"]),
        "label": seg.get("label") or "",
        "source": seg["source"],
        "start": seg["start"],
        "end": seg["end"],
        **({"exact": True} if seg.get("exact") else {}),
    }


def _compact(e: dict[str, Any], cli: dict[str, str]) -> dict[str, Any]:
    """An event for the report: proposals without their full "after" list and diff."""
    e = {k: v for k, v in e.items() if k not in ("after", "diff", "suggestions", "n")}
    if isinstance(e.get("ids"), list):
        e["ids"] = [cli.get(i, i) for i in e["ids"]]
    if isinstance(e.get("id"), str) and e.get("kind") == "tool":
        e["id"] = cli.get(e["id"], e["id"])
    if isinstance(e.get("ops"), list):
        e["ops"] = [_cli_op(op, cli) for op in e["ops"]]
    return e


def _cli_op(op: Any, cli: dict[str, str]) -> Any:
    """``op`` with its moment ids (``id``, the ``ids`` of an order) as CLI ids."""
    if not isinstance(op, dict):
        return op
    op = dict(op)
    if isinstance(op.get("id"), str):
        op["id"] = cli.get(op["id"], op["id"])
    if isinstance(op.get("ids"), list):
        op["ids"] = [cli.get(i, i) if isinstance(i, str) else i for i in op["ids"]]
    return op


class Runner:
    """Plays cases through one app; ``stubs`` puts the fixture stand-ins in place."""

    def __init__(
        self,
        provider: Any,
        budget: Budget,
        work: Path,
        *,
        projects_dir: Path | None = None,
        project_map: dict[str, str] | None = None,
        fixtures: Path = FIXTURES,
        timeout: float = TURN_TIMEOUT_S,
        without: Collection[str] = (),
    ) -> None:
        self.provider, self.budget, self.work = provider, budget, work
        self.without = frozenset(without)  # send-back checks switched off (proposing.SEND_BACKS)
        self.send_backs: list[dict[str, Any]] = []  # the turn's, as the hook is told of them
        self.reads: list[dict[str, Any]] = []  # the turn's intent reader replies, as parsed
        self.built: bool | None = None  # the turn's dialogue_only.offer results (None: no call)
        self.follows: list[dict[str, Any]] = []  # the turn's follow-up answers, as parsed
        self.projects_dir, self.fixtures, self.timeout = projects_dir, fixtures, timeout
        self.project_map = project_map or {}
        self.staged: dict[str, Path | None] = {}
        self.durations: dict[str, float] = {}
        self.client: Any = None
        self.app: Any = None

    @contextlib.contextmanager
    def session(self) -> Iterator[Runner]:
        from fastapi.testclient import TestClient  # noqa: PLC0415

        from cutpoint import ui  # noqa: PLC0415
        from cutpoint.assistant import intent_reader, proposing  # noqa: PLC0415
        from cutpoint.ui.routes import assistant as route  # noqa: PLC0415

        try:  # an older tree has none: its runs record None
            from cutpoint.assistant import dialogue_only  # noqa: PLC0415
        except ImportError:
            dialogue_only = None
        offer = getattr(dialogue_only, "offer", None)
        offers = () if offer is None else ((dialogue_only, "offer", self.noting_offers(offer)),)
        follows = tuple(
            (intent_reader, name, noting(fn))
            for name, noting in (
                ("parse_values", self.noting_values),
                ("parse_more", self.noting_more),
            )
            if (fn := getattr(intent_reader, name, None)) is not None
        )
        stubs = (
            fixture_stubs(self.durations) if self.projects_dir is None else contextlib.nullcontext()
        )
        provider = counted(self.provider, self.budget)
        with (
            stubs,
            patched(
                (route, "assistant_provider", lambda: provider),
                (proposing, "SEND_BACK_OFF", self.without),
                (proposing, "SEND_BACK_SEEN", self.note_send_back),
                (intent_reader, "parse", self.noting_reads(intent_reader.parse)),
                *offers,
                *follows,
            ),
        ):
            self.app = ui.create_app(PORT)
            with TestClient(self.app, base_url=f"http://127.0.0.1:{PORT}") as client:
                client.headers["X-Cutpoint-Token"] = self.app.state.token
                self.client = client
                yield self

    def note_send_back(self, key: str, ops: list[Any]) -> None:
        """The hook of :mod:`cutpoint.assistant.proposing`: a check sent ``ops`` back."""
        self.send_backs.append(
            {"key": key, "ops": copy.deepcopy(ops), "thread": threading.current_thread().name}
        )

    def noting_reads(self, parse: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """``parse`` that also notes each reply it is given in :attr:`reads`; the result and what
        it raises are its own, whatever the note does."""

        def noting(reply: Any) -> Any:
            found = parse(reply)
            try:
                if isinstance(reply, dict):
                    self.reads.append(read_note(reply, found))
            except Exception:  # a note never changes the turn
                logger.debug("chat_eval: intent reply not noted", exc_info=True)
            return found

        return noting

    def noting_values(self, parse: Callable[..., Any]) -> Callable[..., Any]:
        """``parse_values`` that also notes each answer in :attr:`follows`, whatever arguments
        its tree's function takes after the reply (``named`` is noted when it is given the
        names; ``given`` is the reply's ``values``, or the reply itself when it has none); the
        result and what it raises are its own, whatever the note does."""

        def noting(reply: Any, *args: Any, **kwargs: Any) -> Any:
            found = parse(reply, *args, **kwargs)
            try:
                given = reply.get("values", reply) if isinstance(reply, dict) else None
                named = args[0] if args else kwargs.get("named")
                asked = (
                    {}
                    if named is None
                    else {"named": [_cut(n, 20) for n in named if isinstance(n, str)][:12]}
                )
                self.follows.append(
                    {
                        "kind": "values",
                        **asked,
                        "given": _cut_listing(given),
                        "parsed": _cut_listing(found) if isinstance(found, dict) else None,
                    }
                )
            except Exception:  # a note never changes the turn
                logger.debug("chat_eval: follow-up values not noted", exc_info=True)
            return found

        return noting

    def noting_more(self, parse: Callable[..., Any]) -> Callable[..., Any]:
        """``parse_more`` that also notes each answer in :attr:`follows`; the result and what
        it raises are its own, whatever the note does."""

        def noting(reply: Any, *args: Any, **kwargs: Any) -> Any:
            found = parse(reply, *args, **kwargs)
            try:
                given = None
                if isinstance(reply, dict) and "more" in reply:
                    more = reply["more"]
                    given = more if isinstance(more, bool) else type(more).__name__
                parsed = found if isinstance(found, bool) else None
                self.follows.append({"kind": "more", "given": given, "parsed": parsed})
            except Exception:  # a note never changes the turn
                logger.debug("chat_eval: follow-up more not noted", exc_info=True)
            return found

        return noting

    def noting_offers(self, offer: Callable[..., Any]) -> Callable[..., Any]:
        """``offer`` that also notes in :attr:`built` whether code built the turn's proposal
        (true once any call returned true); the result and what it raises are its own."""

        def noting(*args: Any, **kwargs: Any) -> Any:
            result = offer(*args, **kwargs)
            try:
                self.built = bool(self.built) or bool(result)
            except Exception:  # a note never changes the turn
                logger.debug("chat_eval: dialogue offer not noted", exc_info=True)
            return result

        return noting

    def project(self, fixture: str) -> Path | None:
        if fixture not in self.staged:
            if self.projects_dir is None:
                self.staged[fixture] = stage_fixture(
                    fixture, self.work, self.fixtures, self.durations
                )
            else:
                name = self.project_map.get(fixture, fixture)
                try:
                    self.staged[fixture] = stage_project(name, self.projects_dir)
                except FileNotFoundError as err:
                    logger.warning("%s", err)
                    self.staged[fixture] = None
        return self.staged[fixture]

    def run_case(self, case: dict[str, Any]) -> dict[str, Any]:
        """Play ``case`` once; its outcome (``status`` ``skipped`` when it cannot run here)."""
        from cutpoint.assistant import edges as ai_edges  # noqa: PLC0415
        from cutpoint.assistant import intent_reader  # noqa: PLC0415
        from cutpoint.assistant import store as ai_store  # noqa: PLC0415
        from cutpoint.moments import moments_view  # noqa: PLC0415
        from cutpoint.ui.routes.assistant import edge_planner  # noqa: PLC0415

        p = self.project(case["fixture"])
        if p is None:
            return {"status": "skipped", "error": "project not found"}
        hl = json.loads((p / "highlights.json").read_text("utf-8"))
        view = moments_view(hl) or {"candidates": []}
        by_cli = {c["cli_id"]: c for c in view["candidates"]}
        cli = {c["id"]: c["cli_id"] for c in view["candidates"]}
        segments = []
        for row in sequence_of(case, fixture_meta(case["fixture"], self.fixtures)):
            row = row if isinstance(row, dict) else {"id": row}
            c = by_cli.get(row["id"])
            if c is None:
                return {"status": "skipped", "error": f"no moment {row['id']} here"}
            seg = {
                "id": c["id"],
                "source": c["source"],
                "start": row.get("start", c["start"]),
                "end": row.get("end", c["end"]),
                "label": c.get("label") or "",
            }
            if row.get("exact"):
                seg["exact"] = True
            segments.append(seg)
        shutil.rmtree(p / "ui" / "assistant", ignore_errors=True)
        intent_reader._CACHE.clear()
        if case.get("prior"):
            (p / "ui" / "assistant").mkdir(parents=True, exist_ok=True)
            for n, t in enumerate(case["prior"]):
                ai_store.add_turn(
                    p,
                    {
                        "id": f"prior{n}",
                        "user": t["user"],
                        "started": "",
                        "status": "done",
                        "error": None,
                        "events": [],
                        "reply": t.get("reply", ""),
                    },
                )
        planner = edge_planner(self.app, p)
        before_edges = planner.plan(segments)
        self.budget.turn = 0
        self.budget.sent = []
        self.send_backs = []
        self.reads = []
        self.built = None
        self.follows = []
        t0 = time.perf_counter()
        r = self.client.post(
            f"/api/projects/{p.name}/assistant/turns",
            json={"text": case["message"], "segments": segments},
        )
        if r.status_code != 200:
            return {
                "status": "failed",
                "error": f"HTTP {r.status_code}: {r.text[:300]}",
                "requests": self.budget.turn,
                "wall_s": time.perf_counter() - t0,
            }
        tid = r.json()["id"]
        view_ = r.json()
        while view_["status"] == "running":
            if time.perf_counter() - t0 > self.timeout:
                self.client.post(f"/api/projects/{p.name}/assistant/turns/{tid}/cancel")
                view_ = self.client.get(f"/api/projects/{p.name}/assistant/turns/{tid}").json()
                view_["error"] = f"timed out after {self.timeout:g}s"
                break
            time.sleep(POLL_S)
            view_ = self.client.get(f"/api/projects/{p.name}/assistant/turns/{tid}").json()
        wall = time.perf_counter() - t0
        turn = self.app.state.assistant.get(str(p), tid)
        events = view_["events"]
        prop = next((e for e in reversed(events) if e.get("kind") == "proposal"), None)
        before = [_row(s, cli) for s in segments]
        out: dict[str, Any] = {
            "status": view_["status"],
            "error": view_.get("error"),
            "events": [_compact(e, cli) for e in events],
            "requests": self.budget.turn,
            "wall_s": round(wall, 2),
            "send_backs": [
                {"key": b["key"], "ops": [_cli_op(op, cli) for op in b["ops"]]}
                for b in self.send_backs
                if b["thread"] == f"assistant-{tid}"  # not a timed-out turn still running
            ],
            "intent": _plain(getattr(turn, "intent", None)),
            "reader": list(self.reads),
            "follow_ups": list(self.follows),
            "code_built": self.built,
            "before": before,
            "before_edges": {cli.get(k, k): v for k, v in before_edges.items()},
            "before_length": round(ai_edges.length(segments, before_edges), 2),
            "proposal": _compact(prop, cli) if prop else None,
            "after": None,
            "after_edges": None,
            "after_length": round(ai_edges.length(segments, before_edges), 2),
        }
        if prop is not None:
            out["exact_by"] = exact_by(prop.get("ops"), self.budget.sent)
            after_edges = planner.plan(prop["after"])
            out["after"] = [_row(s, cli) for s in prop["after"]]
            out["after_edges"] = {cli.get(k, k): v for k, v in after_edges.items()}
            out["after_length"] = round(float(prop.get("length") or 0.0), 2)
        rows = out["after"] if out["after"] is not None else before
        out["words"] = {s: planner.words(s) for s in {r["source"] for r in rows}}
        return out


def exact_by(ops: Any, sent: list[Any]) -> list[dict[str, Any]]:
    """Who made each exact op of the proposal ``ops`` exact: ``model`` when the model's
    propose_edit call (``sent``, the last one with the same ops in the same order) has
    ``"exact": true`` on it, ``code`` when code set it on a find_words edge, ``unknown`` when no
    call matches (a proposal code offered)."""
    ops = ops if isinstance(ops, list) else []
    names = [o.get("op") if isinstance(o, dict) else None for o in ops]
    raw: list[Any] | None = None
    for s in reversed(sent):
        if isinstance(s, str):  # some models send the list as a JSON string
            try:
                s = json.loads(s)
            except ValueError:
                continue
        if (
            isinstance(s, list)
            and [o.get("op") if isinstance(o, dict) else None for o in s] == names
        ):
            raw = s
            break
    out = []
    for n, op in enumerate(ops):
        if not isinstance(op, dict) or op.get("exact") is not True:
            continue
        by = "unknown" if raw is None else "model" if raw[n].get("exact") is True else "code"
        out.append({"pos": n + 1, "op": op.get("op"), "by": by})
    return out


def verdict(results: list[dict[str, Any]], xfail: bool) -> str:
    runs = [r for r in results if r["status"] != "skipped"]
    if not runs:
        return "skipped"
    n = sum(r["passed"] for r in runs)
    if xfail:
        return "xpass" if n == len(runs) else "xfail"
    return "pass" if n == len(runs) else "fail" if n == 0 else "flaky"


def run_all(runner: Runner, cases: list[dict[str, Any]], runs: int = 1) -> dict[str, Any]:
    """Every case ``runs`` times; ``{cases: {id: {...}}, summary}``."""
    out: dict[str, dict[str, Any]] = {
        c["id"]: {"group": c["group"], "xfail": c.get("xfail"), "runs": []} for c in cases
    }
    with runner.session():
        for n in range(runs):
            for case in cases:
                runner.budget.refused = False
                if runner.budget.spent():
                    res = {"status": "skipped", "error": "request cap reached"}
                else:
                    try:
                        res = runner.run_case(case)
                    except Exception as err:  # one broken case must not end the run
                        logger.exception("%s: crashed", case["id"])
                        res = {"status": "failed", "error": f"crashed: {err!r}"}
                    if runner.budget.refused:  # the cap cut the turn short: not its fault
                        res = {
                            "status": "skipped",
                            "error": "request cap reached",
                            "requests": res.get("requests", 0),
                        }
                if res["status"] == "skipped":
                    res |= {"passed": False, "checks": {}, "failed": []}
                else:
                    res.setdefault("events", [])
                    res.setdefault("requests", 0)
                    res.setdefault("wall_s", 0.0)
                    checks = (
                        evaluate(case["expect"], res)
                        if "before" in res
                        else {"turn": f"{res['status']}: {res.get('error')}"}
                    )
                    res["checks"] = checks
                    res["failed"] = [k for k, v in checks.items() if v]
                    res["passed"] = not res["failed"]
                res.pop("words", None)
                out[case["id"]]["runs"].append(res)
                mark = "ok  " if res["passed"] else "skip" if res["status"] == "skipped" else "FAIL"
                logger.info(
                    "run %d %s %s%s",
                    n + 1,
                    mark,
                    case["id"],
                    ""
                    if res["passed"]
                    else "  " + "; ".join(f"{k}: {res['checks'][k]}" for k in res["failed"])
                    or f"  {res.get('error')}",
                )
    for c in cases:
        out[c["id"]]["verdict"] = verdict(out[c["id"]]["runs"], bool(c.get("xfail")))
    return {"cases": out, "summary": summarize(out, runner.budget.total)}


def summarize(cases: dict[str, dict[str, Any]], requests: int) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    total = [0, 0]
    walls: list[tuple[float, str]] = []
    for cid, c in cases.items():
        runs = [r for r in c["runs"] if r["status"] != "skipped"]
        walls += [(r.get("wall_s", 0.0), cid) for r in runs]
        if c.get("xfail") or not runs:
            continue
        g = groups.setdefault(c["group"], [0, 0])
        for r in runs:
            g[0] += r["passed"]
            g[1] += 1
            total[0] += r["passed"]
            total[1] += 1
    verdicts = [c["verdict"] for c in cases.values()]
    send_backs = count_send_backs([r for c in cases.values() for r in c["runs"]])
    slow = max(walls, default=(0.0, ""))
    return {
        "groups": {
            k: {"passed": a, "runs": b, "rate": round(a / b, 3)} for k, (a, b) in groups.items()
        },
        "overall": {
            "passed": total[0],
            "runs": total[1],
            "rate": round(total[0] / total[1], 3) if total[1] else None,
        },
        "flaky": [cid for cid, c in cases.items() if c["verdict"] == "flaky"],
        "xfail": verdicts.count("xfail"),
        "xpass": [cid for cid, c in cases.items() if c["verdict"] == "xpass"],
        "skipped": [cid for cid, c in cases.items() if c["verdict"] == "skipped"],
        "median_wall_s": round(statistics.median(w for w, _ in walls), 2) if walls else None,
        "slowest": {"case": slow[1], "wall_s": slow[0]},
        "requests": requests,
        "send_backs": send_backs,
    }


def count_send_backs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """How often each send-back key fired: ``{runs, keys: {key: {runs, times}}}`` over the runs
    that were played (a skipped one has no turn)."""
    played = [r for r in runs if r["status"] != "skipped"]
    keys: dict[str, dict[str, int]] = {}
    for r in played:
        fired = [b["key"] for b in r.get("send_backs") or []]
        for key in set(fired):
            counts = keys.setdefault(key, {"runs": 0, "times": 0})
            counts["runs"] += 1
            counts["times"] += fired.count(key)
    return {"runs": len(played), "keys": dict(sorted(keys.items()))}


def print_report(name: str, data: dict[str, Any]) -> None:
    s = data["summary"]
    print(f"\n== {name}")
    for cid, c in data["cases"].items():
        mark = c["verdict"].upper() if c["verdict"] in ("fail", "flaky", "xpass") else c["verdict"]
        line = f"  {mark:<7} {cid}"
        bad = next((r for r in c["runs"] if not r["passed"] and r["status"] != "skipped"), None)
        if bad and c["verdict"] != "xfail":
            line += "  " + "; ".join(f"{k}: {bad['checks'][k]}" for k in bad["failed"])[:300]
        print(line)
    print("  groups:")
    for g, v in sorted(s["groups"].items()):
        print(f"    {g:<14} {v['passed']}/{v['runs']}  {v['rate']:.0%}")
    o = s["overall"]
    if o["runs"]:
        print(f"  overall: {o['passed']}/{o['runs']}  {o['rate']:.0%}")
    if s["flaky"]:
        print(f"  changed between runs: {', '.join(s['flaky'])}")
    print(f"  xfail: {s['xfail']}; xpass: {', '.join(s['xpass']) or 'none'}")
    if s["skipped"]:
        print(f"  skipped: {', '.join(s['skipped'])}")
    sb = s["send_backs"]
    fired = ", ".join(
        f"{k} {v['runs']} ({v['runs'] / sb['runs']:.1%})" for k, v in sb["keys"].items()
    )
    print(f"  send-backs, runs of {sb['runs']}: {fired or 'none'}")
    print(
        f"  turns: median {s['median_wall_s']}s, slowest {s['slowest']['wall_s']}s "
        f"({s['slowest']['case']}); requests: {s['requests']}"
    )


# -- compare -------------------------------------------------------------------------------------
def compare(old: dict[str, Any], new: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per target name in both reports (or the only one of each): the cases that
    ``regressed`` (passed, now fail or flaky), were ``fixed``, are ``new`` or ``gone``, and
    ``not_in_new``: those that passed and are gone (a report does not record which cases were
    selected, so removed from the suite and left out with ``--cases`` look the same). When the
    reports share a target, one only in OLD or only in NEW gets ``only_in`` (``"OLD"`` or
    ``"NEW"``); the passed cases of a target only in OLD are ``not_in_new``."""
    good = ("pass", "xpass")
    pairs = [(k, old[k], new[k]) for k in old if k in new]
    out: dict[str, dict[str, Any]] = {}
    shared = bool(pairs)
    if not pairs and len(old) == 1 and len(new) == 1:
        (ko, vo), (kn, vn) = next(iter(old.items())), next(iter(new.items()))
        pairs = [(f"{ko} -> {kn}", vo, vn)]
    for name, a, b in pairs:
        ca, cb = a["cases"], b["cases"]
        out[name] = {
            "regressed": [
                k
                for k in cb
                if k in ca and ca[k]["verdict"] in good and cb[k]["verdict"] in ("fail", "flaky")
            ],
            "fixed": [
                k
                for k in cb
                if k in ca and ca[k]["verdict"] in ("fail", "flaky") and cb[k]["verdict"] in good
            ],
            "new": [k for k in cb if k not in ca],
            "gone": [k for k in ca if k not in cb],
            "not_in_new": [k for k in ca if k not in cb and ca[k]["verdict"] in good],
        }
    if shared:
        for k in old:
            if k not in new:
                ca = old[k]["cases"]
                passed = [c for c in ca if ca[c]["verdict"] in good]
                out[k] = {
                    "regressed": [],
                    "fixed": [],
                    "new": [],
                    "gone": list(ca),
                    "not_in_new": passed,
                    "only_in": "OLD",
                }
        for k in new:
            if k not in old:
                cb = new[k]["cases"]
                out[k] = {
                    "regressed": [],
                    "fixed": [],
                    "new": list(cb),
                    "gone": [],
                    "not_in_new": [],
                    "only_in": "NEW",
                }
    return out


def print_compare(diff: dict[str, dict[str, Any]]) -> None:
    if not diff:
        print("no target in common")
    for name, d in diff.items():
        if d.get("only_in"):
            other = "NEW" if d["only_in"] == "OLD" else "OLD"
            print(f"target {name}: in {d['only_in']}, not in {other}")
        else:
            print(f"== {name}")
            for k in ("regressed", "fixed", "new", "gone"):
                print(f"  {k}: {', '.join(d[k]) or 'none'}")
        if d["not_in_new"]:
            print(
                "  not in NEW (removed from the suite or not selected with --cases): "
                + ", ".join(d["not_in_new"])
            )


# -- main --------------------------------------------------------------------------------------
def scratch_env(work: Path, *, keep_cache: bool = False) -> None:
    """Point the projects folder, and unless ``keep_cache`` the cache folder, into ``work``
    (before cutpoint reads its config). ``--projects-dir`` keeps the configured cache: the real
    projects' transcript words and audio are read there (and its folders marked used)."""
    os.environ["CUTPOINT_PROJECTS_DIR"] = str(work / "projects")
    if not keep_cache:
        os.environ["CUTPOINT_CACHE_DIR"] = str(work / "cache")
    from cutpoint.state import reset_state  # noqa: PLC0415

    reset_state()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--local", action="store_true", help="ask an Ollama")
    ap.add_argument("--ollama-url", help="Ollama base URL (default: the configured one)")
    ap.add_argument("--ollama-model", help="Ollama model (default: AI Chat's or qwen3.5:9b)")
    ap.add_argument("--chat", action="store_true", help="ask the AI Chat model of config.json")
    ap.add_argument("--cases", nargs="+", help="case ids, groups or tags (globs)")
    ap.add_argument("--runs", type=int, default=1, help="play every case this many times")
    ap.add_argument(
        "--max-requests", type=int, help="stop after this many model requests per run (x --runs)"
    )
    ap.add_argument("--projects-dir", type=Path, help="run against the real projects here")
    ap.add_argument("--project-map", type=Path, help="JSON {fixture: project} for --projects-dir")
    ap.add_argument("--work", type=Path, help="work folder (default: a new temporary one)")
    ap.add_argument("--timeout", type=float, default=TURN_TIMEOUT_S, help="seconds per turn")
    ap.add_argument("--json", type=Path, help="also write every turn and the summaries here")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("OLD", "NEW"))
    ap.add_argument(
        "--without",
        action="append",
        default=[],
        metavar="KEY",
        help="switch this send-back check, repair or built proposal off for the run "
        "(repeatable); keys: fit_to, longer, summary, export, export_only, answer, repair_add_at, "
        "repair_remove, repair_add_present, built_keep, built_cut, built_shorten, built_fit, "
        "built_minutes. "
        "Checks that depend on it go off too (summary needs fit_to)",
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpx2", "httpcore2"):  # the TestClient: not one line per poll
        logging.getLogger(noisy).setLevel(logging.WARNING)
    reconfigure = getattr(sys.stdout, "reconfigure", None)  # a cp1252 console: no mojibake
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    if args.compare:
        old, new = (json.loads(p.read_text("utf-8")) for p in args.compare)
        diff = compare(old, new)
        print_compare(diff)
        bad = any(d["regressed"] or d["not_in_new"] for d in diff.values())
        return 1 if not diff or bad else 0
    if not (args.local or args.chat):
        ap.error("give --local, --chat or both (or --compare)")
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    try:
        cases = select(load_cases(), args.cases)
    except ValueError as err:
        logger.error("%s", err)
        return 1
    if not cases:
        logger.error("no case matches %s", args.cases)
        return 1
    project_map: dict[str, str] = {}
    if args.project_map:
        if args.projects_dir is None:
            ap.error("--project-map needs --projects-dir")
        try:
            project_map = json.loads(args.project_map.read_text("utf-8"))
        except (OSError, ValueError) as err:
            logger.error("cannot read %s: %s", args.project_map, err)
            return 1
        if not isinstance(project_map, dict) or not all(
            isinstance(v, str) for v in project_map.values()
        ):
            logger.error("%s must be a JSON object {fixture: project}", args.project_map)
            return 1
    work = args.work or Path(tempfile.mkdtemp(prefix="chat-eval-"))
    work.mkdir(parents=True, exist_ok=True)
    scratch_env(work, keep_cache=args.projects_dir is not None)
    from cutpoint.assistant import proposing  # noqa: PLC0415
    from cutpoint.assistant.providers import ProviderError  # noqa: PLC0415

    if unknown := sorted(set(args.without) - set(proposing.SEND_BACKS)):
        ap.error(
            f"--without: unknown {', '.join(unknown)}; keys: {', '.join(proposing.SEND_BACKS)}"
        )
    try:
        targets = []
        if args.local:
            targets.append(local_provider(args.ollama_url, args.ollama_model))
        if args.chat:
            targets.append(chat_provider())
    except (ValueError, ProviderError) as err:
        logger.error("%s", err)
        return 1
    report: dict[str, Any] = {}
    budget = Budget(args.max_requests, args.runs)
    for provider in targets:
        name = f"{provider.name}:{provider.model}"
        runner = Runner(
            provider,
            budget,
            work,
            projects_dir=args.projects_dir,
            project_map=project_map,
            timeout=args.timeout,
            without=args.without,
        )
        data = run_all(runner, cases, args.runs)
        data["meta"] = {
            "target": name,
            "runs": args.runs,
            "without": sorted(set(args.without)),
            "cases": len(cases),
            "fixtures": "projects-dir" if args.projects_dir else "fixtures",
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        print_report(name, data)
        report[name] = data
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", "utf-8")
        logger.info("Wrote %s", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
