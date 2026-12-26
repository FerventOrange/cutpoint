"""The words of a summary that claim a change, and the change summary of a diff.

:func:`diff` says what a proposal changes row by row, :func:`change_counts` says it in a line, and
:func:`summary_gap` checks the model's summary against both. Moved out of ``ops`` unchanged; every
name here is importable from :mod:`cutpoint.assistant.ops` too.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from cutpoint.assistant.intent import OUTPUT_TERMS, VERTICAL

LENGTH_EPS = 0.05  # a clip's length must change by more than this to be lengthened/shortened
# Words of a summary that claim a change, and the changes of the diff that make the claim true.
# The words are edit verbs, not adjectives or nouns ("longer", "colorful", "top-grade", "a steep
# drop-in" and "smooth moves" claim nothing); a hyphen before or after a word is no verb either.
CLAIMS = (
    ("extended", r"extend(?:s|ed|ing)?|lengthen(?:s|ed|ing)?", ("lengthened",)),
    ("shortened", r"shorten(?:s|ed|ing)?", ("shortened",)),
    (
        "trimmed",
        r"trim(?:s|med|ming)?|tighten(?:s|ed|ing)?",
        ("trimmed", "lengthened", "shortened"),
    ),
    ("added", r"add(?:s|ed|ing)?|insert(?:s|ed|ing)?", ("added",)),
    (
        "removed",
        # "removed 7 long pauses" (tighten) removes no clip; "drop" is a noun ("the sick drop",
        # #1478): "drops" claims only after it, this, that or which, "dropped" and "dropping"
        # always
        r"(?:remov(?:e|es|ed|ing)|delet(?:e|es|ed|ing)|dropp(?:ed|ing)"
        r"|(?:(?<=\bit )|(?<=\bthis )|(?<=\bthat )|(?<=\bwhich ))drops"
        r"|cut(?:s|ting)? (?:out|down))(?!(?:\s+(?:the|all|any|some|long|longer|dead[- ]air|\d+))*"
        r"\s+(?:pauses?|silences?|dead[ -]air)\b"
        # ... unless the clause goes on to name a clip: "removed the pauses and clip 2", "and
        # the clip with the dog" ("the clips now run 12 s shorter", "the clip now runs
        # shorter", "moments of dead air" name none)
        r"(?![^.;!?\n]*?\band\s+(?:the\s+)?"
        r"(?:(?:clips?|moments?)\s+\d+|(?:clip|moment)\b(?!\s+now)|m\d+)\b))",
        ("removed",),
    ),
    (
        "moved",
        r"move|moved|moving|reorder(?:s|ed|ing)?|rearrang(?:e|es|ed|ing)|shuffl(?:e|es|ed|ing)",
        ("moved",),
    ),
    # "sorted by time" over clips just added is true: they are in that order
    ("sorted", r"sort(?:s|ed|ing)?|order(?:ed|ing)", ("moved", "added")),
    # "named" only before the clips it names and not after a noun: "the clip named arrival" and
    # "the clip named m2" claim nothing (#1712)
    (
        "renamed",
        r"re-?nam(?:e|es|ed|ing)|relabel(?:s|led|ed|ling|ing)?"
        r"|(?<!\bclip\s)(?<!\bclips\s)(?<!\bmoment\s)(?<!\bmoments\s)(?<!\bone\s)"
        r"nam(?:e|ed|ing)(?=\s+(?:it|them|each|every|all|the\s+(?:clips?|moments?)|clips?|m\d+)\b)",
        ("relabelled",),
    ),
)
_CLAIM_WORDS = [(n, re.compile(rf"(?<![\w-])(?:{w})(?![\w-])", re.I), c) for n, w, c in CLAIMS]
_COLOR_WORDS = re.compile(
    r"(?<![\w-])(?:colou?r(?:s|ed|ing)?|regrad(?:e|es|ed|ing)|colou?r[ -]grad\w+)(?![\w-])", re.I
)
# Words of a summary that claim an export setting changed (a set_output op): narrow, so "a
# smoother transition", "the vertical drop" or "the steep vertical section" claim none
# (vertical only as the format: "made it vertical", "vertical 9:16"), nor does a setting kept
# ("captions stay off")
_VERTICAL_SAID = (
    rf"(?:made (?:it )?|to |in |as ){VERTICAL}|vertical(?:[ -]9:16| format| video| version)"
)
_OUTPUT_TERMS = (
    rf"{_VERTICAL_SAID}|{OUTPUT_TERMS}|normali[sz]\w*|(?:fade|cut|crossfade)[ -]transitions?"
)
_OUTPUT_WORDS = re.compile(
    rf"(?<![\w-])(?:{_OUTPUT_TERMS})(?![\w-])"
    r"(?![^\S\n]+(?:stays?|remains?|unchanged|(?:is|are)[^\S\n]+(?:still|unchanged))\b)",
    re.I,
)
# ... and, with a set_output op, a claim verb up to three words before such a setting ("Added
# burned-in captions", "removed the loudness normalization", "added fade transitions"): no
# claim of a clip change. The words between stop at "and", "with", "for" and "from" ("Removed 2
# clips with captions"), and a clause going on to a clip within two words ("Added a fade
# transition and the dog clip", "... with m3") keeps its claim; one going on to another setting
# ("and a fade between the clips", "with the 9:16 crop") does not
_OUTPUT_CLAIM = re.compile(
    r"(?<![\w-])(?:" + "|".join(w for _, w, _ in CLAIMS) + r")(?![\w-])"
    r"(?:[^\S\n]+(?!(?:and|with|for|from)\b)[\w:'-]+){0,3}?[^\S\n]+"
    rf"(?:{_OUTPUT_TERMS}|transitions?|fades?)(?![\w-])"
    r"(?![^.;!?\n]*?\b(?:and|plus|with)(?:[^\S\n]+(?!(?:between|to|into|on|in|for)\b)[\w'-]+){0,2}?"
    r"[^\S\n]+(?:clips?|moments?|m\d+)\b)",
    re.I,
)


def _in_order(ids: list[str], old: dict[str, tuple[int, Any]]) -> set[str]:
    """The most ``ids`` (kept rows, in their new order) that are still in their old order: the
    longest increasing run of old positions. The others count as moved."""
    tails: list[int] = []  # tails[k]: index in ids ending the best run of length k + 1
    prev: list[int] = [-1] * len(ids)
    for i, sid in enumerate(ids):
        pos = old[sid][0]
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if old[ids[tails[mid]]][0] < pos:
                lo = mid + 1
            else:
                hi = mid
        prev[i] = tails[lo - 1] if lo else -1
        if lo == len(tails):
            tails.append(i)
        else:
            tails[lo] = i
    out: set[str] = set()
    i = tails[-1] if tails else -1
    while i >= 0:
        out.add(ids[i])
        i = prev[i]
    return out


CHANGE_ORDER = ("added", "removed", "moved", "lengthened", "shortened", "trimmed", "relabelled")
# How change_counts names a diff change for the user (chat.js CHANGE_NAMES), where not as is
CHANGE_WORDS = {"relabelled": "renamed"}


# How change_counts names set_output's fields
OUTPUT_NAMES = {
    "vertical": "vertical",
    "captions": "captions",
    "loudnorm": "loudnorm",
    "transition": "transition",
    "smart_tail": "smart tails",
    "speech_aware": "speech-aware",
}


def output_parts(output: Mapping[str, Any] | None) -> list[str]:
    """``["vertical on", "transition fade"]`` for a set_output op's fields."""
    parts = []
    for k, v in (output or {}).items():
        if k in OUTPUT_NAMES:
            parts.append(
                f"{OUTPUT_NAMES[k]} {('on' if v else 'off') if isinstance(v, bool) else v}"
            )
    return parts


def change_counts(
    rows: list[dict[str, Any]],
    color: dict[str, Any] | None = None,
    output: Mapping[str, Any] | None = None,
) -> str:
    """``"2 added, 1 lengthened, color auto, captions on"`` for a :func:`diff`, its ``color``
    op and its ``set_output`` fields: what a proposal really changes (``"no change"`` when
    nothing)."""
    n: dict[str, int] = {}
    for row in rows:
        for c in row.get("changes", []):
            n[c] = n.get(c, 0) + 1
    parts = [f"{n[c]} {CHANGE_WORDS.get(c, c)}" for c in CHANGE_ORDER if n.get(c)]
    if color:
        parts.append(f"color {color.get('mode')}")
    parts += output_parts(output)
    return ", ".join(parts) or "no change"


def summary_gap(
    summary: str,
    rows: list[dict[str, Any]],
    color: dict[str, Any] | None = None,
    output: Mapping[str, Any] | None = None,
) -> str | None:
    """A sentence for the model when ``summary`` claims a change (extended, shortened, trimmed,
    added, removed, moved, color, an export setting) that the :func:`diff` ``rows``, ``color``
    op and ``output`` (set_output's fields) do not make; None when every claim holds. With a
    set_output op, a claim verb that goes with an export setting ("Added captions") claims no
    clip change."""
    made = {c for row in rows for c in row.get("changes", [])}
    said = _OUTPUT_CLAIM.sub(" ", summary) if output else summary
    false = [
        name for name, words, needs in _CLAIM_WORDS if words.search(said) and not made & set(needs)
    ]
    if _COLOR_WORDS.search(summary) and not color:
        false.append("color")
    if _OUTPUT_WORDS.search(summary) and not output:
        false.append("changed an export setting")
    if not false:
        return None
    return (
        f"The summary says it {', '.join(false)}, but the ops really make: "
        f"{change_counts(rows, color, output)}. Make the ops do what the summary says, or fix "
        "the summary, and propose again."
    )


def diff(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planned: tuple[Mapping[str, tuple[float, float]], Mapping[str, tuple[float, float]]]
    | None = None,
) -> list[dict[str, Any]]:
    """Per row, in ``after``'s order then the removed rows: ``{id, label, changes, before,
    after}``. ``changes`` is ``["added"]``, ``["removed"]`` or any of ``moved`` (out of its old
    order among the kept rows, counting as few rows as possible), ``lengthened`` and
    ``shortened`` (the clip got longer or shorter), ``trimmed`` (its edges moved, its length did
    not) and ``relabelled``; ``before``/``after`` are ``{pos, start, end, label}`` or None.
    ``planned``: the exported edges of ``before`` and ``after`` (by id); with them a row whose
    range changed is longer or shorter as exported, not as its raw range is."""
    old = {s["id"]: (i, s) for i, s in enumerate(before, 1)}
    new_ids = {s["id"] for s in after}
    stayed = _in_order([s["id"] for s in after if s["id"] in old], old)

    def place(pos: int, s: dict[str, Any]) -> dict[str, Any]:
        return {"pos": pos, "start": s["start"], "end": s["end"], "label": s.get("label", "")}

    rows: list[dict[str, Any]] = []
    for i, s in enumerate(after, 1):
        was = old.get(s["id"])
        if was is None:
            changes = ["added"]
        else:
            changes = []
            if s["id"] not in stayed:
                changes.append("moved")
            if (was[1]["start"], was[1]["end"]) != (s["start"], s["end"]):
                old_s, old_e = (was[1]["start"], was[1]["end"])
                new_s, new_e = (s["start"], s["end"])
                if planned is not None:
                    old_s, old_e = planned[0].get(s["id"], (old_s, old_e))
                    new_s, new_e = planned[1].get(s["id"], (new_s, new_e))
                grew = (new_e - new_s) - (old_e - old_s)
                changes.append(
                    "lengthened"
                    if grew > LENGTH_EPS
                    else "shortened"
                    if grew < -LENGTH_EPS
                    else "trimmed"
                )
            if was[1].get("label", "") != s.get("label", ""):
                changes.append("relabelled")
        rows.append(
            {
                "id": s["id"],
                "label": s.get("label", ""),
                "changes": changes,
                "before": place(*was) if was else None,
                "after": place(i, s),
            }
        )
    for i, s in enumerate(before, 1):
        if s["id"] not in new_ids:
            rows.append(
                {
                    "id": s["id"],
                    "label": s.get("label", ""),
                    "changes": ["removed"],
                    "before": place(i, s),
                    "after": None,
                }
            )
    return rows
