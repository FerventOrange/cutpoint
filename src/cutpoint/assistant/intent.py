"""What a chat message or a model's reply says, read by English-only heuristics: the length a
message asks for (:func:`target_seconds`) or a proposal's summary claims (:func:`claimed_seconds`,
:func:`named_seconds`), whether a message asks for an edit, advice or a removal
(:func:`edits`, :func:`asks_advice`, :func:`wants_removal`), dialogue (:func:`names_dialogue`),
and whether a reply promises work it does not do (:func:`promises`, :data:`ANNOUNCES`). A mix of
kinds is read by the model only (#1478). Regular expressions over English wording, so other languages
read as no intent; :mod:`cutpoint.assistant.intent_reader` reads a user message with the chat model
too, and :func:`merge` joins the two (#1167).
"""

from __future__ import annotations

import contextlib
import re
from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import lru_cache

from cutpoint import state
from cutpoint.assistant.amounts import tolerance

_COUNTS = {
    "a": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
}
_NUM = r"(\d+(?:[.,]\d+)?|(?:" + "|".join(_COUNTS) + r")\b)"
# Possessive spaces: "3", 2,000 spaces and no unit would otherwise be tried at every split of the
# spaces around the dash, which is quadratic (#1408)
_UNIT = r"\s*+-?\s*+(minutes?|mins?|seconds?|secs?|s)\b"
# A length is a duration the message gives to the whole sequence: after a word that says so ("make
# it ~4 min", "get it to 4 minutes", "total of 240 s", "under 2 minutes"), or before one ("4 minutes
# long", "a 90 second reel"). A place or a clip in the video is none: "the clip at 3 minutes",
# "the 2 minute clip", "the first 5 minutes", "around 4:20".
_VIDEO = (
    r"(?:video|montage|reel|edit|cut|sequence|highlights?|compilation|film|movie|trailer|recap)"
)
# "make the video", "the video should be", "keep it to": the length of the whole sequence
_SEQ_CUE = (
    rf"make (?:the|this|that) {_VIDEO}(?: be)?"
    rf"|(?:the |this )?{_VIDEO} (?:should|must|needs to|has to) be"
    r"|it should be|keep it (?:to|at)"
)
_LEN_CUE = (
    r"(?:make it|get it to|bring it to|cut it to|cut to|trim it to|keep it to|keep it under|build"
    r"|(?:cut|trim|bring)(?: it)? down to|trim to|shorten(?: it)? to"
    r"|aim(?:ing)? for|overall|target(?:ing)?(?: of)?|total(?:ling)? of|totall?ing|want|need|~"
    r"|about|around"
    r"|approx\w*|roughly|nearly|almost|under|at most|up to|at least|no more than|no longer than"
    r"|no less than|no shorter than"
    rf"|{_SEQ_CUE})"
)
# How a length bounds the sequence (Intent.length_bound, #1478): at most it ("keep it under 2
# minutes", "2 minutes or less"), at least it ("at least 2 minutes long"), exactly it (the model's
# reading only; checked as about, #1756), else about it. BOUNDS are the model's; BETWEEN is code's,
# for a window the model gave both ends of ("between 2 and 3 minutes": Intent.max_seconds)
ABOUT, AT_MOST, AT_LEAST, EXACTLY, BETWEEN = "about", "at_most", "at_least", "exactly", "between"
BOUNDS = (ABOUT, AT_MOST, AT_LEAST, EXACTLY)
# Where a cut of time comes off the whole edit (Intent.cut_from): shorten's "from"
START, END = "start", "end"
_LOWER_CUE = re.compile(r"\b(?:at least|no less than|no shorter than)\b", re.I)
_UPPER_CUE = re.compile(r"\b(?:under|at most|up to|no more than|no longer than)\b", re.I)
# After a length: "2 minutes or less", "90 s max", "2 minutes or more", "90 s minimum"
_UPPER_AFTER = re.compile(
    r"\s*(?:long\s+)?(?:or (?:less|shorter|under)|max(?:imum)?|tops|at most)\b", re.I
)
_LOWER_AFTER = re.compile(r"\s*(?:long\s+)?(?:or (?:more|longer)|min(?:imum)?|at least)\b", re.I)
# Between a length cue and its number ("make it be ~ 4 min"); possessive, as in _UNIT (#1408)
_CUE_GAP = r"\s*+(?:be\s++|a\s++|an\s++)?~?\s*+"
_LEN_NOUN = (
    r"(?:video|montage|reel|edit|cut|highlights?|compilation|sequence|film|movie|trailer|vlog"
    r"|recap|summary|version)"
)
_BEFORE = re.compile(rf"(?<![\w:.]){_LEN_CUE}{_CUE_GAP}{_NUM}{_UNIT}", re.I)
_AFTER = re.compile(
    rf"(?<![\w:.]){_NUM}{_UNIT}(?:\s+(?:long|total|in total|overall)\b|\s+{_LEN_NOUN}\b)", re.I
)
_CLOCK_CUE = (
    r"(?:make it|get it to|bring it to|total of|target|aim for|keep it under|under|at most|up to"
    r"|cut it to|trim it to|(?:cut|trim|bring)(?: it)? down to|shorten(?: it)? to"
    r"|no more than|no longer than|at least|no less than|no shorter than"
    rf"|want|need|{_SEQ_CUE})"
)
_CLOCK = re.compile(
    rf"(?<![\w:.])(?:{_CLOCK_CUE}\s*(?:be\s+)?(\d{{1,2}}):([0-5]\d)"
    r"|(\d{1,2}):([0-5]\d)\s+(?:long|total|in total))(?![\w:])",
    re.I,
)
# A change to a clip ("by 2 minutes", "trim 5 s") is no length, nor is one named by its id
# ("extend m3 to 60 s").
_CHANGE = re.compile(r"\b(?:by|extra|another|add|more|trim|cut|remove|plus|extend|each)\W*$", re.I)
_SEQ_NOUN = re.compile(
    r"\b(?:whole|total|overall|video|montage|reel|sequence|highlights?|compilation|film|movie"
    r"|trailer|recap)\b",
    re.I,
)
_CLIP_REF = re.compile(rf"\bm\d+\b(?:(?!{_SEQ_NOUN.pattern})[^.!?;\n])*$", re.I)
# How far back from a length the checks look: they run per match, so the whole text would make a
# message with many lengths quadratic.
_LOOKBACK = 300
# A length for each clip ("each clip about 5 s", "clips around 8 seconds", "10 s clips") or a change
# ("30 s more", "5 s longer") is none either.
_SEQ_WORD = rf"\b(?:it|whole|total|overall|{_VIDEO})\b"
_SEQ = re.compile(_SEQ_WORD, re.I)
_PER_CLIP_BEFORE = re.compile(
    rf"\b(?:each|every|per)\b(?:\s+(?:one\s+)?(?:of\s+(?:the|these|those)\s+)?{_VIDEO}\b)?"
    rf"(?:(?!{_SEQ_WORD}|{_NUM}{_UNIT})[^.!?;\n])*$",
    re.I,
)
# The text before a length cue ("make the clips about 5 s long": the cue "about" ends it)
_CUE_END = re.compile(rf"{_LEN_CUE}{_CUE_GAP}$", re.I)
# Right after "clips": seconds are per clip, minutes the whole video ("clips around 2 minutes").
_CLIPS_BEFORE = re.compile(
    r"\bclips?\s*(?:(?:should|must|needs? to|have to)\s+be\s+|are\s+|of\s+|be\s+)?$", re.I
)
_PER_CLIP_AFTER = re.compile(
    r"\s*(?:each|per clip|a clip|clips?|more(?!\s+or\s+less)|extra|longer|shorter)\b", re.I
)
# "4 min and 30 s": the seconds that follow minutes
_AND_SECONDS = re.compile(rf"\s*(?:and\s+)?{_NUM}{_UNIT}", re.I)
_CLIP = re.compile(r"clip", re.I)


def _count(word: str) -> float:
    word = word.lower()
    return float(_COUNTS[word]) if word in _COUNTS else float(word.replace(",", "."))


def _clips_before(before: str) -> bool:
    """Whether ``before`` ends in "clips", also before a length cue ("make the clips about"):
    seconds after it are a clip's length. The cue is stripped only where "clip" is in
    ``before``: it runs per length, and stripping is the slow part (#1408)."""
    return bool(_CLIP.search(before)) and any(
        _CLIPS_BEFORE.search(s) for s in (before, _CUE_END.sub("", before))
    )


def _bound(text: str, cue: str, end: int) -> str:
    """How the length that ends at ``end`` of ``text``, after the length cue ``cue``, bounds the
    sequence (:data:`BOUNDS`)."""
    if _LOWER_CUE.search(cue) or _LOWER_AFTER.match(text, end):
        return AT_LEAST
    if _UPPER_CUE.search(cue) or _UPPER_AFTER.match(text, end):
        return AT_MOST
    return ABOUT


def target_seconds(text: str) -> float | None:
    """The length in seconds that the user's message gives the sequence ("make it ~4 min", "get
    it to 4 minutes", "a 90 second reel", "total of 240 s", "under 2 minutes", "make it 1:30"),
    else None. A place or a clip in the video ("remove the clip at 3 minutes", "the first 5
    minutes", "around 4:20") and a change to a clip ("by 2 minutes") are no length."""
    found = length_ask(text)
    return found[0] if found else None


def length_ask(text: str) -> tuple[float, str] | None:
    """``(seconds, bound)``: the length of :func:`target_seconds` and how it bounds the sequence
    (:data:`BOUNDS`: "under 2 minutes" and "2 minutes or less" at most, "at least 2 minutes"
    at least, else about); None without one."""
    one_clip = bool(_ONE_CLIP_HINT.search(text))
    for pattern in (_BEFORE, _AFTER):
        for m in pattern.finditer(text):
            before = text[max(0, m.start() - _LOOKBACK) : m.start()]
            if _CHANGE.search(before) or (
                _CLIP_REF.search(before) and not _SEQ_NOUN.search(text[m.start() : m.end()])
            ):
                continue
            # a clip named before it ("shorten the first clip to about 30 s"): that clip's (#1369)
            if (
                one_clip
                and _names_clip_before(before)
                and not _SEQ.search(text[m.start() : m.end()])
                and not _WHOLE_AFTER.match(text, m.end())
            ):
                continue
            n, unit = _count(m.group(1)), m.group(2).lower()
            if _PER_CLIP_BEFORE.search(
                text[max(0, m.start(1) - _LOOKBACK) : m.start(1)]
            ) and not _SEQ.search(text[m.end(2) : m.end()]):
                continue
            if _PER_CLIP_AFTER.match(text, m.end()):
                continue
            if not unit.startswith("m") and _clips_before(before):
                continue
            cue = text[m.start() : m.start(1)]
            if not unit.startswith("m"):
                return n, _bound(text, cue, m.end())
            more = _AND_SECONDS.match(text, m.end())
            if more and more.group(2).lower().startswith("s"):
                if _PER_CLIP_AFTER.match(text, more.end()):  # "1 minute and 30 s longer"
                    continue
                return n * 60 + _count(more.group(1)), _bound(text, cue, more.end())
            return n * 60, _bound(text, cue, m.end())
    for m in _CLOCK.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK) : m.start()]
        if not _CLIP_REF.search(before) or _SEQ_NOUN.search(text[m.start() : m.end()]):
            groups = [g for g in m.groups() if g is not None]
            return int(groups[0]) * 60 + int(groups[1]), _bound(text, m.group(), m.end())
    return None


# A length a proposal's summary gives the whole sequence: tied to a cue ("now about 34 s", "a total
# of 90 s", "the video is 1:30", "brings it to 2 min", "now runs 1:30", "90 s in all"). "under 1
# minute", a length without a cue ("added about 12 s") and a place ("now at 0:12") are no claim.
_CLAIM_NUM = _NUM.replace("(", "(?P<n>", 1)
_CLAIM_UNIT = _UNIT.replace("(", "(?P<u>", 1)
_CLAIM_LEN = rf"(?:{_CLAIM_NUM}{_CLAIM_UNIT}|(?P<mm>\d{{1,2}}):(?P<ss>[0-5]\d)(?![\d:]))"
_CLAIM_FILL = (
    r"(?:\s*(?:(?:about|around|roughly|approx\w*|nearly|almost|just|at|to|of|is|now|runs|lasts"
    r"|comes\s+to|for|a)\b|~))*\s*"
)
_CLAIM_BEFORE = re.compile(
    rf"(?<![\w])(?P<cue>now(?!\s+at\b)|total(?:l?ing)?|overall|in all|brings? it to"
    r"|bringing it to|runs|lasts"
    rf"|{_VIDEO}\s+(?:is|runs|lasts))\b{_CLAIM_FILL}{_CLAIM_LEN}",
    re.I,
)
_CLAIM_AFTER = re.compile(rf"(?<![\w:.]){_CLAIM_LEN}\s+(?:in all|in total|total|overall)\b", re.I)
# A cue that needs the sequence as its subject: "the jump is now 8 s", "m3 now runs 12 s", "each
# clip is now 5 s" and "Extended the jump; it is now 8 s" give a clip's length.
_SUBJECT_CUES = ("now", "runs", "lasts")
_CLAUSE = re.compile(r"[^.;!?\u3002\uff01\uff1f\u061f\n()]*$")
_SENTENCE = re.compile(r"[^.!?\u3002\uff01\uff1f\u061f\n]*$")
_OTHER_SUBJECT = re.compile(
    rf"\bm\d+\b|\b(?:each|every|per)\b|\b(?:the|this|that)\s+(?!{_VIDEO}\b)\w+\s+(?:is|was|runs"
    r"|lasts)\b",
    re.I,
)
_CLIP_CHANGE = re.compile(r"\b(?:extend|lengthen|trimm?|shorten)\w*", re.I)
# A subject cue with the sequence named as its subject ("the montage now lasts 34 s"), or another
# ("the laugh now runs 12 s", "the jump now lasts 8 s")
_VIDEO_SUBJECT = re.compile(rf"\b(?:the|this|that|whole|final)\s+{_VIDEO}\b", re.I)
_NOUN_NOW = re.compile(
    rf"\b(?:the|this|that)\s+(?!{_VIDEO}\b|whole\b|final\b)\w+\s+(?:now\b|(?:is|was|runs|lasts)\b)",
    re.I,
)
# After a length: a change ("12 s longer"), a clip's ("5 s each") or a place in the source ("12:30
# in the source") is no sequence length.
_NOT_SEQ_AFTER = re.compile(
    r"\s*(?:long\s+)?(?:longer|shorter|more|less|extra|each|apiece|per\b|a clip|a piece"
    r"|(?:in|of|from|into)\s+the\s+(?:source|recording|stream|original|footage|vod))\b",
    re.I,
)
# Before a length in its clause: a change that takes it as object ("Cut 20 s in total", "Removed a
# total of 20 s", "Added three clips totalling 15 s")
_CHANGE_VERB = re.compile(
    r"\b(?:add(?:ed|ing|s)?|cut(?:ting|s)?|trimm?(?:ed|ing|s)?|remov\w*|delet\w*|dropp?\w*"
    r"|extend\w*|lengthen\w*|shorten\w*|shav\w*|sav(?:e|ed|es|ing)|took|tak(?:e|es|ing)"
    r"|gain\w*|lost|los(?:e|es|ing))\b",
    re.I,
)
# Between the change and the length, a word that makes the length the sequence's ("Added the laugh
# for a total of 90 s", "Trimmed m3, bringing it to 34 s")
_CHANGE_TO = re.compile(rf"\b(?:for|to|into|bringing|making|so|now|it|{_VIDEO})\b", re.I)
_PART = re.compile(r"[^.;:,!?\u3002\uff01\uff1f\u061f\n()]*$")
# After a length, up to the next number or the end of its part
_PART_AFTER = re.compile(r"[^.;:,!?\n()\d]*")
# The next part, when it is about the length ("60 s, which you asked for", "60 s total, you would
# need more footage", "60 s, as requested")
_NEXT_PART = re.compile(r",\s*((?:which|that|as|you\w*|requested|asked)\b[^.;:,!?\n()]*)", re.I)
# In a length's part: a length asked for, negated or hypothetical, not the sequence's current one
# ("You asked for a total of 60 s", "not the 60 s overall you wanted", "60 s in total would require
# more footage", "there isn't enough footage for 60 s total", "closer to 60 s overall", "a total of
# 60 s isn't reachable yet"). Unsure means no claim (#743).
_HEDGE = re.compile(
    r"\b(?:not|never|cannot|no\s+(?:more|further|way)|would|could|might|if|unless|enough"
    r"|possible|impossible|you|ask(?:ed)?|want(?:ed)?|request(?:ed)?|target|goal|reach\w*"
    r"|need\w*|requir\w*|toward|towards|closer|below|under|(?:short|shy)\s+of)\b|n['\u2019]t\b",
    re.I,
)
_THE = re.compile(r"\bthe\s+$", re.I)
_BY = re.compile(
    r"\bby\s+(?:(?:about|around|roughly|approx\w*|nearly|almost|just)\s+|~\s*)?$", re.I
)
# "4 min 30 s overall": the minutes before the seconds
_MINUTES_BEFORE = re.compile(rf"(?<![\w.,]){_NUM}\s*-?\s*(?:minutes?|mins?)\s+(?:and\s+)?$", re.I)


def _claim_value(m: re.Match[str]) -> float:
    if m.group("mm") is not None:
        return float(int(m.group("mm")) * 60 + int(m.group("ss")))
    n = _count(m.group("n"))
    if not m.group("u").lower().startswith("m"):
        if minutes := _MINUTES_BEFORE.search(m.string, max(0, m.start("n") - 40), m.start("n")):
            return _count(minutes.group(1)) * 60 + n
        return n
    more = _AND_SECONDS.match(m.string, m.end())
    if more and more.group(2).lower().startswith("s"):
        return n * 60 + _count(more.group(1))
    return n * 60


def claimed_seconds(summary: str) -> float | None:
    """The length in seconds that a proposal's ``summary`` gives the whole sequence, the last one
    tied to a cue ("now about 34 s", "a total of 90 s", "the video is now 90 seconds", "now runs
    1:30", "90 s in all"), else None. A bound ("under 1 minute"), a length without a cue ("added
    about 12 s") and a clip's length ("the jump is now 8 s", "m3 now runs 12 s") are no claim.
    Unlike :func:`target_seconds`, which reads what the user asks for."""
    found: list[tuple[int, float]] = []
    for m in _CLAIM_AFTER.finditer(summary):
        if not _other_length(m):
            found.append((m.start(), _claim_value(m)))
    for m in _CLAIM_BEFORE.finditer(summary):
        if _other_length(m):
            continue
        if m.group("cue").lower() in _SUBJECT_CUES:
            clause = _CLAUSE.search(summary, 0, m.end("cue")).group()  # type: ignore[union-attr]
            sentence = _SENTENCE.search(summary, 0, m.start()).group()  # type: ignore[union-attr]
            if (
                _OTHER_SUBJECT.search(clause)
                or _NOUN_NOW.search(clause)
                or (_CLIP_CHANGE.search(sentence) and not _VIDEO_SUBJECT.search(clause))
            ):
                continue
        found.append((m.start(), _claim_value(m)))
    return max(found)[1] if found else None


_NAMED_LEN = re.compile(rf"(?<![\w:.]){_CLAIM_LEN}", re.I)
# Before a length: the length before a change ("from 34 s to 60 s", "up from 0:34"). Other
# lengths stay: "at 34 s", "the 34 s cut", "(now 34 s)" and "34 s more or less" can be the
# sequence's, and a correct summary is never flagged for a length left out.
_FROM = re.compile(
    r"\bfrom\s+(?:(?:about|around|roughly|approx\w*|nearly|almost|just)\s+|~\s*)?$", re.I
)


def named_seconds(summary: str) -> list[float]:
    """Every length that ``summary`` names, once each in the order named, tied to a cue or not
    ("now 34 s", "60 s, which you asked for", "1:30"), in seconds; not the length before a change
    ("from 34 s to 60 s")."""
    out: list[float] = []
    for m in _NAMED_LEN.finditer(summary):
        at = m.start("n") if m.group("n") is not None else m.start("mm")
        # "4 min 30 s" is one length, read from either number
        if not _FROM.search(summary, max(0, at - 40), at) and (value := _claim_value(m)) not in out:
            out.append(value)
    return out


def _other_length(m: re.Match[str]) -> bool:
    """Whether the length of a claim match is another one than the sequence's: in parentheses
    ("(12 s in all)"), a change or a clip's ("12 s longer", "5 s each"), a place in the source
    ("12:30 in the source"), the object of a change ("Cut 20 s in total", "Removed a total of
    20 s") or a length asked for, negated or hypothetical ("You asked for a total of 60 s", "not
    the 60 s overall you wanted", "60 s, which you asked for", "60 s total isn't reachable")."""
    text = m.string
    at = m.start("n") if m.group("n") is not None else m.start("mm")
    head = text[max(0, at - _LOOKBACK) : at]
    if head.rfind("(") > head.rfind(")") or _NOT_SEQ_AFTER.match(text, m.end()):
        return True
    part = _PART.search(head).group()  # type: ignore[union-attr]
    after = _PART_AFTER.match(text, m.end()).group()  # type: ignore[union-attr]
    nxt = _NEXT_PART.match(text, m.end() + len(after))
    if _THE.search(part) or any(_HEDGE.search(s) for s in (part, after, nxt[1] if nxt else "")):
        return True
    if _BY.search(part):  # "Trimmed it by 20 s overall": a change
        return True
    verbs = list(_CHANGE_VERB.finditer(part))
    return bool(verbs) and not _CHANGE_TO.search(part, verbs[-1].end())


# A text reply that says more work follows ("Now let me search for ...") without doing it, and a
# message that asks for an edit: such a reply gets the one nudge to go on with the tools.
ANNOUNCES = re.compile(
    r"(?:^|[.!?:\n])\s*(?:(?:now|ok|okay|next|first|so|alright)\b,?\s*)?(?:let me|let's|i'll|i will"
    r"|i am going to|i'm going to|i need to|i should)\s+(?:now\s+)?(?:search|find|look|add|check"
    r"|extend|build|get|propose|put|trim|lengthen|pick|select|create|make|fetch|query|use|grab)\b",
    re.I,
)
# A message that asks for an edit: a turn that ends in text gets the one nudge toward a proposal.
# A question that asks for advice ("what would you trim?", "anything to fix?") asks none.
_ADVICE = re.compile(
    r"\s*(?:what|which|why|where|when|who|how\b(?!\s+about)|is|are|does|do|should|any|anything)\b",
    re.I,
)
_EDIT_ASK = re.compile(
    r"\b(?:make|build|add|put|place|change|extend|lengthen|trim|shorten|remove|delete|move|reorder"
    r"|sort|create|assemble|cut|fix|longer|shorter|arrange|include|insert|swap|replace|color|grade"
    r"|stitch|splice|tighten|rename|keep)\b",
    re.I,
)
# Edit words that are common in help questions too ("how do I use the timeline?", "can it use my
# GPU?"): an edit only where they open a clause or follow a request word ("drop the intro", "ok,
# use the laugh", "can you take out the menu part?", "let's start with the crash"). "use" after
# "you" or "we" only with a moment or a time later in the sentence ("can you use m3?", "can you use
# the laugh at 12:30?"; not "can you use my GPU?", "we use OBS to record.")
_EDIT_LEAD = re.compile(
    r"(?:(?:^\s*|[.!;,]\s*|\b(?:please|just|then|and|also|you|we|let's)\s+)"
    r"(?:drop|get rid|take out|(?:open|start|end)\s+with)"
    r"|(?:^\s*|[.!;,]\s*|\b(?:please|just|then|and|also|let's)\s+)use"
    r"|\b(?:you|we)\s+use(?=[^.?!]*\b(?:m\d+|\d+:\d\d)\b))\b",
    re.I,
)
_LAST_SENTENCE = re.compile(r"[^.:;!\u3002\uff01\uff1f\u061f]*$")
# The last sentence of a reply that promises a lookup next ("I'll search each one now.", "Let me
# check the transcript"); not one that offers it ("I'll search more if you want") nor one with
# another verb ("Let me know if ...", "I'll leave it there", "Let's call it a draw")
_PROMISES = re.compile(
    r"(?:(?:now|ok|okay|next|so|alright|then)\b,?\s*)?(?:let's\s+(?:now\s+|also\s+|first\s+"
    r"|next\s+)?(?:search|find|look|check|scan|query|fetch)|(?:let me|i'll|i will|i need to"
    r"|i am going to|i'm going to|i'm gonna)\s+(?:now\s+|also\s+|first\s+|next\s+)?(?:search"
    r"|find|look|check|scan|query|fetch|get(?!\s+back)|view|watch|run|try|go through|do that"
    r"|do it))\b",
    re.I,
)
# ... or one that is only a moment asked for ("One moment", "Give me a second"; not "One moment
# stands out: ...", "A moment later, she laughs")
_MOMENT_ONLY = re.compile(
    r"(?:(?:please\s+)?give me|just)?\s*(?:one|a)\s+(?:moment|sec(?:ond)?)", re.I
)
# ... but not one that gives its answer after a colon: a time, a moment id, a quoted word or a
# clause ("Let me check: she says it at 12:30", "Let's look at it another way: the jump is the
# best part"); a list of what is looked for next stays a promise ("Let me check for the other
# terms: grifter, loser, and curse words")
_ANSWERED = re.compile(
    r"\d|\bm\d+\b|\"|(?<!\w)'|'(?!\w)|\b(?:is|are|was|were|says|said|has|have|had|appears?"
    r"|shows?|does|did|no|not|none|nothing|never|only)\b|n't\b",
    re.I,
)
# ... or one that opens with a gerund, only when it ends in "now" or the reply in an ellipsis
# ("Searching now.", "Checking the transcript..."; not "Looking at the transcript, she never
# says it.")
_GERUND = re.compile(r"(?:searching|looking|checking|scanning)\b", re.I)
_NOW = re.compile(r"\bnow$", re.I)
_COLON = re.compile(r":\s+")
_OFFERS = re.compile(
    r"\b(?:if you|would you|do you|want me|you want|you'd like|you would like|next time|later)\b"
    r"|(?<!see )(?<!check )\bif\b",
    re.I,
)
_SENTENCES = re.compile(r"[.!?]+\s+|[\u3002\uff01\uff1f\u061f]+\s*|\n+")


QUESTION_MARKS = ("?", "\uff1f", "\u061f")  # ASCII, full-width (Chinese, Japanese) and Arabic


def ends_question(text: str) -> bool:
    """Whether ``text`` ends in a question mark (:data:`QUESTION_MARKS`), after trailing space."""
    return text.rstrip().endswith(QUESTION_MARKS)


_ASK_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f\u061f])\s*|\n+")
_REQUEST = re.compile(r"(?:hey,?\s*)?(?:can|could|would|will)\s+(?:you|we)\b", re.I)
_TAG = re.compile(r",\s*(?:ok|okay|right)\s*[?\uff1f\u061f]+$", re.I)


def asks_question(text: str) -> bool:
    """Whether some sentence of ``text`` ends in a question mark (:data:`QUESTION_MARKS`) and is a
    question, not a polite request ("can you trim it?", "add the laugh, ok?"). A question followed
    by an edit counts; a question with no mark does not."""
    return any(
        ends_question(part) and not _REQUEST.match(part) and not _TAG.search(part.rstrip())
        for part in _ASK_SPLIT.split(text.strip())
    )


def promises(text: str) -> bool:
    """Whether a reply ends in a promise of a lookup (:data:`_PROMISES`), or in a colon with
    nothing after it in any language: work announced and not done. A question is no promise."""
    text = re.sub(r"\u2019", "'", text).rstrip()
    trails = text.endswith(("...", "\u2026"))  # an ellipsis: more follows
    text = text.rstrip(".!\u2026 \u3002\uff01")
    if text.endswith(":"):
        return True
    if ends_question(text):
        return False
    last = _SENTENCES.split(text)[-1].strip().lstrip("*_#>- ")
    if _MOMENT_ONLY.fullmatch(last):
        return True
    head, after = last, ""
    if colon := _COLON.search(last):  # a colon before a space, not one in a time (12:30)
        head, after = last[: colon.start()], last[colon.end() :]
    if _OFFERS.search(last) or _ANSWERED.search(after):
        return False
    if _GERUND.match(head):  # "Looking at the rest, nothing else." answers
        if _ANSWERED.search(head.partition(",")[2]):
            return False
        return trails or bool(_NOW.search(last))
    return bool(_PROMISES.match(head))


def edits(text: str) -> bool:
    """Whether ``text`` has an edit word (:data:`_EDIT_ASK`, :data:`_EDIT_LEAD`)."""
    return bool(_EDIT_ASK.search(text) or _EDIT_LEAD.search(text))


def asks_advice(text: str) -> bool:
    """Whether a message is a question that asks for advice, not for an edit: it ends in a question mark
    and opens with an advice word or has no edit word or color change (:func:`colors`) ("what
    would you trim?", "should I drop the intro?", "how do I use the timeline?", "can it be 40 s
    long?"). "could we add the laugh?" and "could you boost the saturation?" ask for an edit. With only a leading edit word, a last sentence that opens with an
    advice word asks for advice too ("Let's start with the basics: what is a style?"). One rule
    for the proposal nudge and the auto-fill offer."""
    text = text.rstrip()
    if not ends_question(text):
        return False
    if _ADVICE.match(text) or _EDIT_ASK.search(text) or colors(text) or renames(text):
        return bool(_ADVICE.match(text))
    if not _EDIT_LEAD.search(text):
        return True
    return bool(_ADVICE.match(_LAST_SENTENCE.search(text[:-1]).group()))  # type: ignore[union-attr]


_REMOVES = re.compile(
    r"\b(?:remove|delete|drop|clear|get rid|discard|take out|cut out|replace|swap|start over"
    r"|from scratch)\b",
    re.I,
)


def wants_removal(text: str) -> bool:
    """Whether a message asks to take clips out (so a proposal may drop half of them), unless the
    words before the verb in its clause negate it ("don't remove the intro"); a clear counts
    only when not negated either (:func:`wants_clear`)."""
    return _wanted(_REMOVES, text) or wants_clear(text)


# A message that asks to empty the sequence: only then may a proposal remove every clip.
CLEARS = re.compile(
    r"\b(?:start (?:over|again|fresh|from scratch)|from scratch|begin again"
    r"|(?:clear|empty)(?: out)? (?:the |my )?(?:whole |entire )?(?:sequence|timeline)"
    r"|(?:remove|delete|drop|clear)\s+(?:everything|all (?:of )?(?:the |my )?clips?"
    r"(?=\s*(?:$|[.,;!]|and\b|from\b|in\b))))",
    re.I,
)


_DIALOGUE = re.compile(
    r"(?<![\w-])(?:dialogu?e|conversations?|banter|commentary"
    r"|(?:talk|talking|chat|chatting) (?:clips?|moments?|scenes?|parts?|bits?|segments?|shots?)"
    r"|(?:some|more|the|any) (?:talk|talking|chat)(?! about))"
    r"(?![\w-])",
    re.I,
)
# A request that is said not to be wanted: "no dialogue", "without the banter".
_NEG = re.compile(
    r"(?<![\w-])(?<!\bwhy\s)(?:don'?t|do\s+not|never|no|not|without|stop|avoid)(?![\w-])(?:\W+\w+){0,3}\W*$",
    re.I,
)

_CLAUSE_BREAK = re.compile(r"[,;:.!?]|(?<![\w-])(?:but|just|instead|rather|then)(?![\w-])", re.I)


# Any negating word anywhere before a cut verb ("don't trim", "I wouldn't trim", "no transitions
# and trim 30 s"): in doubt the backup reading stays silent and the model decides (#1839)
# ("don't", "don`t", "wouldnt"; not "want" or "front")
_NEGATOR = re.compile(
    r"(?<![\w-])(?:not|never|no|without|stop|avoid|cannot|dont|cant"
    r"|(?:did|does|is|are|was|were|has|have|had|could|should|would|must|need|wo)nt"
    r"|\w+n['\u2019\u2018\u02bc`\u00b4]t)(?![\w-])",
    re.I,
)


@state.register_cache
@lru_cache(maxsize=64)
def _first_negator_end(text: str) -> int:
    """Where the first :data:`_NEGATOR` of ``text`` ends, else past its end: one search per
    message, not one per verb (#1839)."""
    m = _NEGATOR.search(text)
    return m.end() if m else len(text) + 1


def _verb_negated(text: str, start: int) -> bool:
    """Whether a negating word (:data:`_NEGATOR`) comes anywhere before the verb at ``start`` in
    ``text``; one after it does not count ("trim 30 s but don't touch the intro")."""
    return _first_negator_end(text) <= start


def _verb_wanted(pattern: re.Pattern[str], text: str) -> bool:
    """Whether ``pattern`` (a verb) matches ``text`` somewhere with no negating word before it."""
    return any(not _verb_negated(text, m.start()) for m in pattern.finditer(text))


def _wanted(pattern: re.Pattern[str], text: str) -> bool:
    """Whether ``pattern`` matches ``text`` somewhere that the words before it do not negate."""
    return any(not _negated(text, m.start()) for m in pattern.finditer(text))


def _negated(text: str, start: int) -> bool:
    """Whether the words before ``start`` in ``text`` negate what starts there; only the clause
    it is in: a "no" before a comma or "but" is not about it."""
    return bool(_NEG.search(_CLAUSE_BREAK.split(text[max(0, start - 40) : start])[-1]))


def wants_clear(text: str) -> bool:
    """Whether the message asks to empty the sequence (:data:`CLEARS`), unless the words before
    it in its clause negate it ("don't start over", "please do not remove all clips")."""
    return _wanted(CLEARS, text)


def names_dialogue(text: str) -> bool:
    """Whether the message asks for dialogue (dialogue, conversation, banter, commentary, talk or
    chat moments), unless the words before it negate it ("no dialogue")."""
    return _wanted(_DIALOGUE, text)


# A length in English units or a clock time, wherever it is
_NUM_UNIT = re.compile(rf"(?<![\w:.]){_NUM}{_UNIT}", re.I)
_ANY_CLOCK = re.compile(r"(?<![\w:.])\d{1,2}:[0-5]\d(?![\w:])")
# Before a length: a place or a part of the video in English ("at 3 minutes", "the first 5
# minutes", "after 2 minutes"); before a clock time also "around 4:20", "from 1:30"
_AT = r"\b(?:at|after|before|until|till)\s+"
_EDGE = r"(?:first|last|opening|closing|final|ending|beginning|next)"
_PLACE = re.compile(rf"(?:{_AT}|\bthe\s+{_EDGE}\s+)$", re.I)
# "the last minute", "the final second": an edge of the video with no number, no length of it
_EDGE_UNIT = re.compile(rf"\bthe\s+{_EDGE}\s+(?:minutes?|mins?|seconds?|secs?)\b", re.I)
# A range of the video ("keep only 2:00 to 3:00", "remove 2 to 3 minutes"): a keep, cut, remove,
# delete, trim or drop verb directly before it (no "it": "make it 2 to 3 minutes", "get it down
# from 4:00 to 2:30" ask for a length) and no length word after it ("2-3 minutes long")
_RANGE_VERB = r"\b(?:keep|only|cut|remove|delete|trim|drop)\s+(?:(?:only|just|from)\s+)*"
_RANGE_SEP = r"\s*(?:to|until|till|through|[-\u2013])\s*"
_RANGE_BEFORE = re.compile(rf"{_RANGE_VERB}{_NUM}(?::[0-5]\d)?{_RANGE_SEP}$", re.I)
_RANGE_VERB_END = re.compile(rf"{_RANGE_VERB}$", re.I)
_CLOCK_RANGE_AFTER = re.compile(rf"{_RANGE_SEP}\d{{1,2}}:[0-5]\d", re.I)
_LENGTH_AFTER = re.compile(r"\s*(?:long|in length|total|overall|in all|altogether)\b", re.I)
_AT_PLACE = re.compile(rf"{_AT}$", re.I)  # a moment's place only ("the clip at 3 minutes")
_CLOCK_PLACE = re.compile(
    rf"\b(?:at|around|near|after|before|from|until|till)\s+$|\bthe\s+{_EDGE}\s+$", re.I
)
# After a length: the part it is taken from ("2 minutes from the intro", "10 s off the end")
_TAKEN_FROM = re.compile(r"\s+(?:from|off|out\s+of)\b", re.I)


# "each clip", "per clip": a clip's length follows. Stricter than _PER_CLIP_BEFORE, whose bare
# "per" also opens "per favore" (Italian) or "per minuut" (Dutch); used only by _set_aside
_PER_CLIP_STRICT = re.compile(
    rf"\b(?:each|every|per\s+(?:clip|one|{_VIDEO}))\b"
    rf"(?:\s+(?:one\s+)?(?:of\s+(?:the|these|those)\s+)?{_VIDEO}\b)?"
    rf"(?:(?!{_SEQ_WORD}|{_NUM}{_UNIT})[^.!?;\n])*$",
    re.I,
)


def _last_word(text: str) -> int:
    """Where the last word of ``text`` (regex ``\\w``) starts, past the non-word characters after
    it: a match of :data:`_CHANGE` starts there, so searching from there finds the same."""
    end = len(text)
    while end and not (text[end - 1].isalnum() or text[end - 1] == "_"):
        end -= 1
    start = end
    while start and (text[start - 1].isalnum() or text[start - 1] == "_"):
        start -= 1
    return start


def _last_words(text: str, n: int) -> int:
    """Where the last ``n`` words of ``text`` split at whitespace (regex ``\\s``) start, 0 with
    fewer: a match of words and the whitespace after them (:data:`_PLACE`: up to two words)
    that ends ``text`` starts no earlier, so searching from there finds the same."""
    parts = text.rsplit(None, n)
    return len(parts[0]) if len(parts) > n else 0


def _clock_range_start(text: str, before: str, end: int) -> bool:
    """Whether the clock time that ends at ``end`` starts a range of the video ("keep only 2:00
    to 3:00"): a range verb directly before it and no length word after the range."""
    to = _CLOCK_RANGE_AFTER.match(text, end)
    return bool(
        to
        and _RANGE_VERB_END.search(before, _last_words(before, 5))
        and not _LENGTH_AFTER.match(text, to.end())
    )


# Read up to five times per message (Intent.from_regex). Per length, the checks of the text
# before it search only from where a match can start: from the window start, a message with many
# lengths took a second (#1408).
@state.register_cache
@lru_cache(maxsize=4)
def _set_aside(text: str) -> tuple[bool, bool]:
    """Whether any, and whether every, length in English units or clock time in ``text`` is one
    an English rule of :func:`target_seconds` sets aside as no length of the video: a change
    ("30 s longer", "by 2 minutes"), a clip's length ("each clip 5 s", "10 s clips"), a moment's
    place ("m3 at 1:30", "the clip at 3 minutes", "the first 5 minutes") or a part taken off ("cut
    2 minutes from the intro"). (False, False) without any."""
    found: list[bool] = []
    one_clip = bool(_ONE_CLIP_HINT.search(text))
    for m in _NUM_UNIT.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK) : m.start()]
        found.append(
            bool(
                _CHANGE.search(before, _last_word(before))
                or _CLIP_REF.search(before)
                or (
                    one_clip
                    and _names_clip_before(before)
                    and not _WHOLE_AFTER.match(text, m.end())
                )
                or _PER_CLIP_STRICT.search(before)
                or _PLACE.search(before, _last_words(before, 2))
                or (
                    _RANGE_BEFORE.search(before, _last_words(before, 5))
                    and not _LENGTH_AFTER.match(text, m.end())
                )
                or _PER_CLIP_AFTER.match(text, m.end())
                or _TAKEN_FROM.match(text, m.end())
                or (not m.group(2).lower().startswith("m") and _clips_before(before))
            )
        )
    for m in _ANY_CLOCK.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK) : m.start()]
        found.append(
            bool(
                _CHANGE.search(before, _last_word(before))
                or _CLIP_REF.search(before)
                or _CLOCK_PLACE.search(before, _last_words(before, 2))
                or (
                    _RANGE_BEFORE.search(before, _last_words(before, 5))
                    and not _LENGTH_AFTER.match(text, m.end())
                )
                or _clock_range_start(text, before, m.end())
            )
        )
    found.extend(True for _ in _EDGE_UNIT.finditer(text))
    return any(found), bool(found) and all(found)


# The edge of the video before a length ("the first 5 minutes"): _PLACE without its "at" and
# "after" places
_EDGE_PLACE = re.compile(rf"\bthe\s+{_EDGE}\s+$", re.I)


@state.register_cache
@lru_cache(maxsize=4)
def names_part(text: str) -> bool:
    """Whether every length in English units or clock time in ``text`` is set aside only as a
    part of the video: an edge ("trim the first 5 minutes", "the last minute") or a range ("keep
    only 2:00 to 3:00"), none as a change ("30 s longer"), a clip's length ("each clip 5 s") or a
    part taken from it ("cut 2 minutes from the intro"). False without any length."""
    found: list[bool] = []
    one_clip = bool(_ONE_CLIP_HINT.search(text))
    for m in _NUM_UNIT.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK) : m.start()]
        part = _EDGE_PLACE.search(before, _last_words(before, 2)) or (
            _RANGE_BEFORE.search(before, _last_words(before, 5))
            and not _LENGTH_AFTER.match(text, m.end())
        )
        other = (
            _CHANGE.search(before, _last_word(before))
            or _CLIP_REF.search(before)
            or (one_clip and _names_clip_before(before))
            or _PER_CLIP_STRICT.search(before)
            or _PER_CLIP_AFTER.match(text, m.end())
            or _TAKEN_FROM.match(text, m.end())
            or (not m.group(2).lower().startswith("m") and _clips_before(before))
        )
        found.append(bool(part and not other))
    for m in _ANY_CLOCK.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK) : m.start()]
        part = (
            _EDGE_PLACE.search(before, _last_words(before, 2))
            or (
                _RANGE_BEFORE.search(before, _last_words(before, 5))
                and not _LENGTH_AFTER.match(text, m.end())
            )
            or _clock_range_start(text, before, m.end())
        )
        found.append(
            bool(
                part
                and not (_CHANGE.search(before, _last_word(before)) or _CLIP_REF.search(before))
            )
        )
    found.extend(True for _ in _EDGE_UNIT.finditer(text))
    return bool(found) and all(found)


# A range the message keeps ("keep only 2:00 to 3:00", "only keep 1:00-1:30", "keep from 2 to 3
# minutes"): the verb "keep" directly before it ("only" alone also starts a length, "make it only 2
# to 3 minutes"). Each end a clock time or digits with a unit; the first may take the second's unit
# ("2 to 3 minutes"). A range in units counts only after "from": "keep 2 to 3 minutes" may be a
# length
_KEEP_VERB = re.compile(r"\b(?:only\s+)?keep\s+(?:(?:only|just)\s+)*(from\s+)?$", re.I)
_RANGE_UNIT = r"\s*+-?\s*+(?:minutes?|mins?|seconds?|secs?|s)\b"
_KEPT_RANGE = re.compile(
    rf"(?<![\w:.])(?:(?P<m1>\d{{1,2}}):(?P<s1>[0-5]\d)|(?P<n1>\d+(?:\.\d+)?)(?P<u1>{_RANGE_UNIT})?)"
    rf"{_RANGE_SEP}"
    rf"(?:(?P<m2>\d{{1,2}}):(?P<s2>[0-5]\d)(?![\w:])|(?P<n2>\d+(?:\.\d+)?)(?P<u2>{_RANGE_UNIT}))",
    re.I,
)


def _range_end(m: re.Match[str], n: int, unit: str | None) -> float:
    """Seconds of end ``n`` (1 or 2) of a :data:`_KEPT_RANGE` match, a bare number in ``unit``."""
    if m.group(f"m{n}") is not None:
        return float(int(m.group(f"m{n}")) * 60 + int(m.group(f"s{n}")))
    minutes = (unit or "").strip(" -").lower().startswith("m")
    return float(m.group(f"n{n}")) * (60 if minutes else 1)


# After a range: the clip it is in ("0:30 to 1:00 of m3"), or "out" ("keep 2:00 to 3:00 out")
_CLIP_AFTER = re.compile(r"\s+(?:of|in|from)\s+(?:clip\s+)?m\d+\b", re.I)
_OUT_AFTER = re.compile(r"\s+out\b", re.I)


def _part_range(text: str, m: re.Match[str]) -> bool:
    """Whether the :data:`_KEPT_RANGE` match ``m`` may be a part of the edit to keep or cut: two
    clock times, or a range verb directly before it ("cut 3:00 to 4:00", "remove 2 to 3
    minutes"), and no length word after it. "make it 50-60 seconds" and "1 to 2 s fades" are
    none."""
    if _LENGTH_AFTER.match(text, m.end()):
        return False
    if m.group("m1") is not None and m.group("m2") is not None:
        return True
    before = text[max(0, m.start() - _LOOKBACK) : m.start()]
    return bool(_RANGE_VERB_END.search(before, _last_words(before, 5)))


def kept_range(text: str) -> tuple[float, float] | None:
    """The part of the edited video an English message keeps, in its seconds ("keep only 2:00 to
    3:00" (120, 180), "only keep 1:00-1:30" (60, 90), "keep from 2 to 3 minutes" (120, 180)), else
    None: a range in units without "from" ("keep just 2 to 3 minutes"), a cut or length wording
    ("cut 1:00-1:30", "cut out only 1:00 to 2:00", "make it only 2 to 3 minutes", "keep it 2-3
    minutes long"), a range of one clip ("in m3 keep only 0:10 to 0:20", "keep only 0:30 to 1:00
    of m3"), a negated keep ("don't keep 0:30 to 1:00, cut it", "keep 2:00 to 3:00 out"), more
    than one range of the edit (:func:`_part_range`), or a range whose end is not after its
    start. A proposal that misses it is replaced by the keep_range code builds at these
    times (``Proposing._kept``)."""
    ranges = [m for m in _KEPT_RANGE.finditer(text) if _part_range(text, m)]
    if len(ranges) > 1:
        return None  # "keep only 1:00 to 2:00 and 3:00 to 4:00": one keep_range can't
    found: list[tuple[float, float]] = []
    for m in ranges:
        before = text[max(0, m.start() - _LOOKBACK) : m.start()]
        verb = _KEEP_VERB.search(before, _last_words(before, 5))
        if not verb:
            continue
        # "don't keep 0:30 to 1:00", "no need to keep ...", "keep 2:00 to 3:00 out": no keep
        if _NEG.search(_CLAUSE_BREAK.split(before[: verb.start()])[-1]) or _OUT_AFTER.match(
            text, m.end()
        ):
            return None
        if _CLIP_REF.search(before) or _CLIP_AFTER.match(text, m.end()):
            return None  # a range of one clip, not of the edit
        clocks = m.group("m1") is not None and m.group("m2") is not None
        if not clocks and not verb.group(1):
            continue  # a range in units only after "from"
        if m.group("n1") is not None and m.group("u1") is None and m.group("n2") is None:
            continue  # "1 to 2:00": no unit for the first end
        end = _range_end(m, 2, m.group("u2"))
        start = _range_end(m, 1, m.group("u1") or m.group("u2"))
        found.append((start, end))
    return found[0] if found and found[0][1] > found[0][0] else None


def excludes_length(text: str) -> bool:
    """Whether every English length or clock time in ``text`` is set aside as no length of the
    video (:func:`_set_aside`), for :func:`cut_seconds`; the model's reading of a length wins
    over it (#1787). One left over ("trim the first 5 minutes so it's 3 min", "each clip 5 s and
    the whole video 2 minutes") may be the video's length, and a length in another language
    ("une vidéo de 3 minutes", "video de 1:30") sets nothing aside."""
    return _set_aside(text)[1]


# An English verb that takes time off ("trim the first 5 minutes", "cut 2 minutes from the intro",
# "shorten m3"): no removal, though a model may read one
_TRIM_VERBS = r"trim(?:s|med|ming)?|shorten(?:s|ed|ing)?|shav(?:e|es|ed|ing)|tighten(?:s|ed|ing)?"
_TRIMS = re.compile(rf"\b(?:{_TRIM_VERBS}|cut(?:s|ting)?)\b", re.I)
# The same without "cut", which also removes ("cut the crash"); a length after it sets aside
# ("cut 2 minutes from the intro") is read by _set_aside
_TRIMS_TIME = re.compile(rf"\b(?:{_TRIM_VERBS})\b", re.I)
# Other English ways to take time off, with a length set aside: "take 30 seconds off the end",
# "lose 2 minutes from the intro", "skip the first 5 minutes", "make it 30 s shorter"
_TAKES_OFF = re.compile(
    r"\b(?:los(?:e|es|ing)|skip(?:s|ped|ping)?|shorter|(?:take|takes|taking|took)\b[^.!?;\n]*"
    r"\boff)\b",
    re.I,
)
_LONGER = re.compile(r"\blonger\b", re.I)
# One clip named anywhere ("m3", "clip 3", "the second clip", "the last clip"): its time is that
# clip's, not the edit's. Keep _ONE_CLIP_HINT in step: every match of this must match it too
_ONE_CLIP = re.compile(
    r"\bm\d+\b|\bclip\s*#?\d+\b|\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth"
    r"|ninth|tenth|last|final|opening|closing|next|previous|\d+(?:st|nd|rd|th))\s+"
    r"(?:clip|moment|segment|shot)\b",
    re.I,
)


# ... before a length in the same clause with no word of the whole video between them ("shorten
# the first clip to about 30 s", "make clip 2 10 seconds"; not "remove the last clip and make it 2
# minutes" or "cut the opening clip, I want 90 s"): the length is that clip's (#1369)
_ONE_CLIP_REF = re.compile(
    rf"(?:{_ONE_CLIP.pattern})"
    rf"(?:(?!{_SEQ_WORD}|\b(?:and|then|but|target|in all)\b)[^.!?;,\n])*$",
    re.I,
)
# A word of the whole edit after a length ("2 minutes total", "90 s overall"): the video's
_WHOLE_AFTER = re.compile(r"\s*(?:total|overall|in all|altogether)\b", re.I)
# A clip named in an "each ..." phrase: "each clip" is a clip's length, "every pause, max 90 s"
# is not
_CLIP_NOUN = re.compile(r"\b(?:clip|moment|segment|shot)s?\b|\bper\s+one\b", re.I)
# A change after a length ("5 s longer", "10 s more"): no clip's length
_CHANGE_AFTER = re.compile(r"\s*(?:more(?!\s+or\s+less)|extra|longer|shorter)\b", re.I)
# A clip's length after it: "5 s each", "8 seconds per clip"
_EACH_AFTER = re.compile(r"\s*(?:each|per clip|a clip)\b", re.I)
# Text every match of _ONE_CLIP contains, in any slice of a message ("m3", "clip 3", an ordinal's
# last letters and a clip noun): text without it names no clip, so its lengths skip the slower
# _ONE_CLIP_REF search
_ONE_CLIP_HINT = re.compile(
    r"m\d|clip\s*#?\d|(?:st|nd|rd|th|al|ng|xt|us)\s+(?:clip|moment|segment|shot)", re.I
)
# Text every clip's length (:func:`clip_seconds`) needs: a clip noun, "each" or "per one"
_CLIP_LENGTH_HINT = re.compile(r"m\d|clip|moment|segment|shot|each|per\s+one", re.I)


def _names_clip_before(before: str) -> bool:
    """Whether :data:`_ONE_CLIP_REF` finds a clip named in the clause that ends ``before``. Its
    match has no ``.!?;,``, so the search starts after the last of them."""
    start = max(before.rfind(c) for c in ".!?;,") + 1
    return bool(_ONE_CLIP_HINT.search(before, start) and _ONE_CLIP_REF.search(before, start))


# A change to the length of the whole edit (#1787): a length right before "longer" or "shorter"
# ("make it 30 s longer", "a minute shorter", "half a minute longer"), or after "add" or "give it"
# ("add 30 seconds", "give it another 30 s") or "extend it by" ("lengthen the video by 1 min").
# Not one clip's or each clip's ("make each clip 5 s longer", "make m3 5 s longer", "make the
# clips 5 s longer", "the laugh should be 5 s longer", "add 5 s to each clip", "add a minute-long
# clip"); a cut ("trim 30 seconds", "shorten it by 20 s") is :func:`cut_seconds`'.
# After a length: the change word ("30 s longer", "30 seconds more"; not "2 minutes more
# interesting" or "4 minutes more or less")
_LONGER_AFTER = re.compile(
    r"\s*(longer|shorter|(?:more|extra)(?=\s*(?:$|[,.;!?)\n]|(?:please|of|to|at|in|on)\b)))\b",
    re.I,
)
_ADD_BEFORE = re.compile(
    rf"\b(?:add(?:ing)?(?:\s+on)?|give\s+it|(?:extend|lengthen)\s+(?:it|the\s+{_VIDEO})\s+by)"
    r"\s+(?:(?:another|an?\s+extra|extra|about|around|roughly)\s+|~\s*)?$",
    re.I,
)
# "longer by", "shorter by" before the length ("make it longer by 30 s")
_BY_BEFORE = re.compile(
    r"\b(longer|shorter)\s+by\s+(?:(?:about|around|roughly|another)\s+|~\s*)?$", re.I
)
# "half a minute": half of the "a minute" read
_HALF = re.compile(r"\bhalf\s+$", re.I)
# Another subject just before the length ("the laugh should be", "make this one"); the whole edit
# ("the video", "the whole thing") is none
_OTHER_NOUN = re.compile(
    rf"\b(?:the|this|that|these|those|its|his|her|their|my|your)\s+"
    rf"(?!(?:whole|entire|final|full)\b|{_VIDEO}\b)[a-z]+\b",
    re.I,
)
# After an added length: a clip of that length or one it goes to ("a minute-long clip", "add 5 s
# to each clip", "add 10 s to the laugh"); the end or the start of the edit, or the edit, is fine
_ADD_ELSEWHERE = re.compile(
    r"\s*(?:-?\s*long\b|(?:more\s+)?clips?\b|each\b|per\s+clip\b|a\s+clip\b|(?:to|onto|on)\s+"
    rf"(?!(?:it|this)\b|the\s+(?:(?:end|start|beginning|ending|whole)\b|{_VIDEO}\b)))",
    re.I,
)
# The rest of an added length's clause, up to a mark or "and"
_CLAUSE_REST = re.compile(r"[^,.;!?\n]*?(?=\s+and\b|[,.;!?\n]|$)", re.I)
# ... that names each clip, one clip or a place by one ("at the end of each clip", "before the
# crash", "to the start of the jump", "to the end of m3"); the edit's own ends, a way to make it
# ("by adding more clips", "with the best clips") and a time ("before posting") are fine
_CLIP_PLACE = re.compile(
    r"\b(?:each|every|per)\b|\bm\d+\b|\b(?:before|after|around)\s+(?:the|this|that|m\d+|clip)\b"
    r"|\b(?:start|end|beginning|ending)\s+of\s+(?!(?:it|this)\b|the\s+(?:whole\s+)?"
    rf"{_VIDEO}\b)",
    re.I,
)
# A part of the video right after a change ("30 more seconds of the crash", "spend 30 s more on
# the intro", "add 30 s of the intro"): the change is about that part, not the whole edit
_PART_OF = re.compile(
    r"\s*(?:(?:more|extra)\s+)?(?:of|on|for)\s+(?:the|this|that|these|those)\s+"
    rf"(?!(?:whole|entire|final|full)\b|{_VIDEO}\b)",
    re.I,
)
# The edit as it is, compared with ("30 s longer than before"): no place by a clip
_THAN_NOW = re.compile(
    r"\bthan\s+(?:before|now|it\s+(?:is|was)(?:\s+now)?|the\s+current\s+\w+)\b", re.I
)
# After the change word: each clip's change ("5 s longer each", "10 s more clips")
_EACH_CHANGE = re.compile(r"\s*(?:each|apiece|per\s+clip|a\s+clip|clips?)\b", re.I)
# "another minute": a count of one, for "add another minute"
_ANOTHER_UNIT = re.compile(r"\banother\s+(minute|min|second|sec)\b", re.I)
# A length with "more" or "extra" before its unit ("30 more seconds"), or none
_CHANGE_NUM = re.compile(rf"(?<![\w:.]){_NUM}(?:\s+(more|extra))?{_UNIT}", re.I)


def length_change(text: str) -> float | None:
    """The seconds an English message asks to add to the whole edit (negative: to take off),
    for the turn to fit the edit to its planned length plus that (#1787): "make it 30 s longer"
    30, "a minute shorter" -60, "half a minute longer" 30, "make it longer by 30 s" 30, "30 more
    seconds" 30, "add 30 seconds" 30, "give it another 30 s" 30, "extend it by 1 min and 30 s"
    90; else None. One clip's or each clip's change is none ("make each clip 5 s longer", "make
    m3 5 s longer", "make the clips 5 s longer", "the laugh should be 5 s longer", "add 5 s to
    each clip", "add 3 s before the crash"), nor is a negated one ("don't make it 30 s longer")
    or a cut ("trim 30 seconds")."""
    return _read_change(text)


def _about_part(text: str, end: int) -> bool:
    """Whether the rest of the clause after a change that ends at ``end`` ties it to a part of
    the video: each clip, one clip or a place by one (:data:`_CLIP_PLACE`, :data:`_ONE_CLIP`;
    "than before" is none) or a part right after it (:data:`_PART_OF`)."""
    rest = _THAN_NOW.sub(" ", _CLAUSE_REST.match(text, end).group())  # type: ignore[union-attr]
    return bool(_PART_OF.match(text, end) or _CLIP_PLACE.search(rest) or _ONE_CLIP.search(rest))


def _read_change(text: str) -> float | None:
    """:func:`length_change`, read."""
    text = _ANOTHER_UNIT.sub(r"another 1 \1", text)  # "add another minute": one more
    one_clip = bool(_ONE_CLIP_HINT.search(text))
    for m in _CHANGE_NUM.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK) : m.start()]
        minutes = m.group(3).lower().startswith("m")
        if not minutes and _MINUTES_BEFORE.search(before):  # "1 minute and 30 s": read with it
            continue
        seconds, end = _count(m.group(1)) * (60 if minutes else 1), m.end()
        more = _AND_SECONDS.match(text, end) if minutes else None
        if more and not more.group(2).lower().startswith("m"):
            seconds, end = seconds + _count(more.group(1)), more.end()
        if minutes and m.group(1).lower() == "a" and _HALF.search(before):
            seconds /= 2
        if (
            _CLIP_REF.search(before)
            or (one_clip and _names_clip_before(before))
            or _PER_CLIP_STRICT.search(before)
            or _clips_before(before)
        ):
            continue
        word = _LONGER_AFTER.match(text, end)
        by = _BY_BEFORE.search(before, _last_words(before, 4))
        sign = None
        if m.group(2):  # "30 more seconds"
            sign, word_end, subject = 1, end, before
        elif word is not None:
            sign = -1 if word.group(1).lower() == "shorter" else 1
            word_end, subject = word.end(), before
        elif by is not None:
            sign = -1 if by.group(1).lower() == "shorter" else 1
            word_end, subject = end, before[: by.start()]
        if sign is not None:
            if (
                _OTHER_NOUN.search(subject, _last_words(subject, 4))
                or _EACH_CHANGE.match(text, word_end)
                or _about_part(text, word_end)
            ):
                continue
        elif _ADD_BEFORE.search(before, _last_words(before, 6)):
            if _ADD_ELSEWHERE.match(text, end) or _about_part(text, end):
                continue
            sign = 1
        else:
            continue
        # a negated change in its clause ("don't make it 30 s longer", "not 30 s longer, ...")
        if _NEG.search(_CLAUSE_BREAK.split(text[max(0, m.start() - 40) : m.start()])[-1]):
            continue
        return sign * seconds
    return None


def excludes_removal(text: str) -> bool:
    """Whether ``text`` has an English trim, cut or shorten verb or a length an English rule
    sets aside (any, :func:`_set_aside`). Where it does, :func:`wants_removal` and
    :data:`CLEARS` have decided whether it removes clips, so :func:`merge` takes no removal from
    the model ("trim the first 5 minutes" takes time off); a removal in another language, also
    one at a time ("lösche den Clip bei 1:30"), sets nothing aside."""
    return bool(_TRIMS.search(text)) or _set_aside(text)[0]


def trims_time(text: str) -> bool:
    """Whether ``text`` asks to take time off: an English trim, shorten, shave or tighten verb
    (a bare "cut" alone does not count: "cut the crash" removes it), or a cut verb with a
    length an English rule sets aside (any, :func:`_set_aside`: "cut 2 minutes from the
    intro", "cut the first 5 minutes"), as is a take, lose or skip verb or "shorter" with one
    ("take 30 seconds off the end", "skip the first 5 minutes", "make it 30 s shorter"; not
    "make it 30 s longer" or "the clip at 1:30"), and a remove, delete or drop verb right before
    an edge of the video (:func:`_removes_edge`: "remove the first 5 minutes"). Not where any
    negating word comes before the verb (:func:`_verb_negated`: "don't trim the first 5 minutes",
    "no transitions and trim 30 s"; in doubt the model decides, #1839). Such a turn gets a late
    rule to cut with ``shorten`` or ``cut_range`` (``Prompting._messages``)."""
    if _verb_wanted(_TRIMS_TIME, text):
        return True
    if not _set_aside(text)[0]:
        return False
    return (
        _verb_wanted(_TRIMS, text)
        or (_verb_wanted(_TAKES_OFF, text) and not _LONGER.search(text))
        or _removes_edge(text) is not None
    )


# A shorter whole edit asked in English: "shorter" or "tighter" after it, this, that or the edit
# ("make it a bit shorter", "make the video a little shorter"; not "why is it shorter") or
# opening the message ("a bit shorter"), "shorten it", "trim it down", "cut this down"; not a
# part, a clip or a crop ("make the intro shorter", "use shorter clips", "a tighter crop") nor
# a comparison ("shorter than 2 s")
_A_BIT = (
    r"(?:(?:a\s+)?(?:little\s+)?(?:bit|little|lot|tad|touch)\s+"
    r"|(?:much|even|way|slightly|somewhat)\s+)?"
)
_SHORTER = re.compile(
    r"(?<!\bis\s)(?<!\bwas\s)\b(?:it|this|that|the\s+(?:edit|video|sequence|cut|whole\s+thing))"
    r"\s+(?:(?:(?:should|must|could|can|needs?\s+to|has\s+to)\s+)?(?:be|get)\s+)?"
    rf"{_A_BIT}(?:shorter|tighter)\b(?!\s+than\b)"
    # opening the message, alone in its clause ("a bit shorter", "shorter please"; not "tighter
    # framing")
    rf"|\A\s*{_A_BIT}(?:shorter|tighter)\b(?=\s*(?:$|[,.;:!?]|please\b|now\b|overall\b))"
    r"|\bshorten\s+(?:it|this|that|the\s+(?:edit|video|sequence|cut))\b"
    r"|\b(?:trim|cut|pare|slim)\s+(?:it|this|that|things)\s+down\b",
    re.I,
)


def asks_shorter(text: str) -> bool:
    """Whether ``text`` asks for a shorter whole edit (:data:`_SHORTER`), not negated in its
    clause ("don't make it shorter", "no need to make it shorter") and with no "longer"
    anywhere ("make it shorter here, longer there" says no direction). Such a turn's
    proposal may not make the edit longer (``Proposing._send_back``, #1815)."""
    # the match starts at its subject ("it shorter"), so "no need to make" is within the
    # negation's reach
    return _wanted(_SHORTER, text) and not _LONGER.search(text)


# An add asked in English ("add the outro", "put the laugh back in", "swap m3 for the goal", "with
# more action", "don't forget to add the goal"). Narrow: a missed one costs a round, one read by
# mistake turns the check off. So no past form ("you added too many clips"), and "more",
# "another" and "extra" only after a word that wants them (not "more dynamic", "remove the extra
# clips"); "only include the kills" leaves clips out
_ADDS = re.compile(
    r"(?<!\binstead\sof\s)\b(?:(?:add|adding|insert|inserting|append|appending"
    r"|swap|swapping|replace|replacing|substitute)\b"
    r"|(?<!\bonly\s)includ(?:e|ing)\b(?!\s+only\b)"
    # "bring in the goal", "mix the laugh in", "put it back" (not "put it in the middle", "get
    # back to the action")
    r"|(?:put|bring|get|mix)(?:ting|ing)?\s+(?:in\b"
    r"|(?:\w+\s+){0,5}?back\b(?!\s+(?:to|up|down|under|below)\b)"
    r"|(?:\w+\s+){1,5}?in\b(?=\s*(?:$|[,.;:!?]|(?:and|but|again|too|please)\b)))"
    r"|(?:with|want|need|see|show|give\s+(?:me|us|it))\s+"
    r"(?:(?:a\s+)?(?:bit|little|lot|some|even|much)\s+)?(?:more|another|extra)\b)",
    re.I,
)
_FORGET_ADD = re.compile(r"\b(?:don'?t|do\s+not)\s+forget\s+to\s+(?:add|include|insert)\b", re.I)


def asks_add(text: str) -> bool:
    """Whether ``text`` asks in English to add or swap in clips (:data:`_ADDS`), not negated in
    its clause ("shorter, but don't add anything"; "don't forget to add" asks): such a turn's
    proposal may add clips that make a shorter edit longer (``Proposing._send_back``, #1852).
    :attr:`Intent.adds` with no model reading of the clips (:func:`merge`, #1855)."""
    text = text.replace("\u2019", "'")  # _NEG reads a straight apostrophe
    return bool(_FORGET_ADD.search(text)) or _wanted(_ADDS, text)


# Pauses inside clips, after a verb that takes them out in the same clause ("cut the dead air",
# "remove long pauses in clip 3", "get rid of the silences"), or the verb "tighten" with no
# length ("tighten it"; "tighten it by 20 s" takes time off): the tighten op (#1386)
_PAUSE_WORDS = r"(?:pauses?|silences?|silent (?:parts?|bits?|gaps?)|dead (?:air|time|space))"
_TAKES_OUT = (
    r"remov(?:e|es|ed|ing)|cut(?:s|ting)?|drop(?:s|ped|ping)?|delet(?:e|es|ed|ing)|trim(?:s|med)?"
    r"|shorten(?:s|ed)?|shrink(?:s|ing)?|kill(?:s|ed)?|get rid of|take out|cut out|lose"
)
_TIGHTENS = re.compile(
    rf"(?<![\w-])(?:{_TAKES_OUT})(?![\w-])"
    # no clip between the verb and the pauses: "remove the clip with the long silence" drops it
    r"(?:(?!\b(?:clips?|moments?|m\d+)\b)[^.;,!?\n]){0,40}?"
    rf"(?<![\w-]){_PAUSE_WORDS}(?![\w-])"
    # "the silence at the start" is a clip's edge: a trim; "from the clips" or "from clip 3"
    # names the clips the pauses go from ("from the clip's start" is an edge again)
    r"(?!\s+(?:at|before|after|from(?!\s+(?:(?:the|all|every|each)\s+)?"
    r"(?:(?:clips?|moments?)(?:\s+\d+)?|it|them|m\d+)\b(?!['\u2019])))\b)",
    re.I,
)
_TIGHTEN_VERB = re.compile(r"(?<![\w-])tighten(?:s|ed|ing)?(?![\w-])", re.I)
# A length of the pauses themselves, the op's max_pause, not time to cut: "pauses longer than
# 2 seconds", "silences that are over 1.5 s", "pauses of 2 s or more", "the pauses down to 1
# second", "2-second pauses"
_PAUSE_LENGTH = re.compile(
    rf"(?<![\w-]){_PAUSE_WORDS}\s+(?:(?:that|which)\s+(?:are|is)\s+)?"
    r"(?:(?:longer|more|greater) than|over|above|beyond|down to|to|of(?:\s+(?:more than|over))?)"
    rf"\s+{_NUM}{_UNIT}|(?<![\w:.]){_NUM}{_UNIT}\s+(?:long\s+)?{_PAUSE_WORDS}(?![\w-])",
    re.I,
)
# An edge of the video after "tighten": a part to tighten, not time to cut ("tighten the first 5
# minutes", #1839)
_TIGHTEN_EDGE = re.compile(
    r"(?<![\w-])tighten(?:s|ed|ing)?\s+(?:(?:just|only)\s+)?the\s+"
    rf"(?:first|opening|last|final|closing)\s+{_NUM}{_UNIT}",
    re.I,
)


def tightens(text: str) -> bool:
    """Whether an English message asks to take the pauses out of its clips: a verb that takes
    out pauses, silences or dead air with no clip between them ("cut the dead air", "remove
    long pauses in clip 3"; not "remove the clip with the long silence"), or "tighten"; either
    with no length in English units but one of the pauses or an edge it tightens ("remove pauses
    longer than 2 s", "tighten the first 5 minutes"; "tighten it by 20 s", "remove the pauses
    and cut 20 s" take time off). Negated, it asks none ("don't remove the pauses"). Such a turn
    gets a late rule to use ``tighten`` (``prompting.cut_rule``)."""
    if _NUM_UNIT.search(_TIGHTEN_EDGE.sub(" ", _PAUSE_LENGTH.sub(" ", text))):  # a cut: shorten
        return False
    return _wanted(_TIGHTENS, text) or _wanted(_TIGHTEN_VERB, text)


# Word-level tightening asked for in so many words (#1711): every pause or silence after a verb
# that takes it out in the same clause ("cut every pause", "remove all the pauses", "trim each
# silence"; not "keep all the pauses"), snappy ("make it snappy"; not "too snappy" or "less
# snappy"), or jump cuts as a verb ("jump cut it", "jump cut every line") or asked for ("add jump
# cuts", "more jump cuts"; not "the jump cuts feel awkward", "reduce the jump cuts", "the jump
# cut between clip 2 and 3", "with jump cuts it looks cheap")
_EVERY_PAUSE = re.compile(
    rf"(?<![\w-])(?:{_TAKES_OUT}|tighten(?:s|ed|ing)?)(?![\w-])[^.;,!?\n]{{0,30}}?"
    r"(?<![\w-])(?:every|each|all)\s+(?:(?:the|of\s+the|single)\s+)*(?:pauses?|silences?)"
    r"(?![\w-])"
    r"|(?<![\w-])(?<!too\s)(?<!less\s)snapp(?:y|ier)(?![\w-])"
    r"|(?<![\w-])(?<!\bthe\s)(?<!\ba\s)(?<!\ban\s)(?<!\bthat\s)(?<!\bthis\s)(?<!\bone\s)"
    r"(?<!\bany\s)jump[ -]?cut(?:ting)?\s+(?:it|this|that|them|the|every|each|all|between)\b"
    r"|(?<![\w-])(?:add(?:s|ing)?|use|more)\s+(?:some\s+|more\s+)?jump[ -]?cuts?"
    r"(?![\w-])",
    re.I,
)
# Below this a pause length the message names ("the pauses down to 1 second", "pauses over 1.5
# s") cuts word by word: every_pause; the dead_air default's threshold (ops.DEAD_AIR_S)
WORD_LEVEL_PAUSE_S = 2.0


def every_pause(text: str) -> bool:
    """Whether an English message asks to cut every pause, word by word: "cut every pause",
    "remove all the pauses", "make it snappy", "jump cut it", or a request to take the pauses
    out (:func:`tightens`) that names a pause length under :data:`WORD_LEVEL_PAUSE_S` ("trim the
    pauses down to 1 second"); not negated ("not too snappy", "don't cut every pause") and not
    with a pause length of :data:`WORD_LEVEL_PAUSE_S` or more ("cut all pauses over 2 s"). Such a
    turn gets the word-level late rule (``prompting.cut_rule``); dead air alone does not (#1711).
    A length in English units, other than one of the pauses, takes time off instead, as in
    :func:`tightens`."""
    if _NUM_UNIT.search(_PAUSE_LENGTH.sub(" ", text)):  # a length to cut: shorten
        return False
    named = [
        _count(m.group(1) or m.group(3))
        for m in _PAUSE_LENGTH.finditer(text)
        if not (m.group(2) or m.group(4)).lower().startswith("m")
    ]
    if any(x >= WORD_LEVEL_PAUSE_S for x in named):  # dead air, whatever every or all says
        return False
    if tightens(text) and named:
        return True
    return _wanted(_EVERY_PAUSE, text)


# Words of an export setting the set_output op sets (#1385), read both here (the request) and in
# a proposal's summary (``ops.summary_gap``). "vertical" is the footage's in "the vertical drop",
# "a vertical wall" and the like
VERTICAL = (
    r"vertical(?![ -](?:drops?|walls?|faces?|lines?|climbs?|jumps?|gains?|sections?|ascents?"
    r"|descents?|metres?|meters?|feet)\b)"
)
OUTPUT_TERMS = r"9:16|captions?|subtitles?|loudness|crossfades?|smart[ -]?tails?|speech[ -]aware"
# An export setting asked for: Vertical 9:16, captions, loudness, the transition, Smart tails or
# Speech-aware cuts. "reel" alone is none (a length rule reads it), nor is "fade out at the end";
# portrait and shorts need a format around them ("in portrait", "for shorts"), not "a portrait of
# the dog" or "he's in shorts"; a transition its kind or the joins ("fade transitions", "no
# transitions", "transitions between the clips"), not "the transition into the crash"
_OUTPUTS = re.compile(
    rf"(?<![\w-])(?:{VERTICAL}|{OUTPUT_TERMS}|(?:in|to|as) portrait"
    r"|portrait (?:mode|format|video|version|orientation)|(?:for|as|to) (?:youtube )?shorts"
    r"|shorts format|tiktok|normali[sz]e (?:the )?(?:audio|loudness|volume)"
    r"|(?:fade|cut|crossfade|hard|soft)[ -]transitions?|no transitions?"
    r"|transitions? (?:to|as|into) (?:a )?(?:fades?|cuts?|crossfades?)"
    r"|(?:add(?:ed)?|remov(?:e|ed)|drop(?:ped)?) (?:the |all )?transitions|transitions (?:as |to )?fades"
    r"|transitions? between (?:the |all (?:the )?|each )?clips"
    r"|(?:turn|switch)(?:ed)? (?:on|off) (?:the )?transitions?|fades? between)(?![\w-])",
    re.I,
)


def outputs(text: str) -> bool:
    """Whether an English message names an export setting the set_output op sets
    (:data:`_OUTPUTS`); negated too ("no captions" sets captions off). Such a turn gets a late
    rule for set_output (``prompting.output_rule``) and counts as asking for an edit."""
    return bool(_OUTPUTS.search(text))


# The words that name each set_output field (#1821), for :func:`output_fields`. They are
# broad on purpose: a word that may name a setting keeps it (a field the user asked for and
# lost is worse than one kept that nobody asked for). "vertical" here is any ("the vertical
# drop" keeps the field), a "fade" any fade, "talk" or "words" the speech, "ends" the tails
_FIELD_WORDS = {
    "vertical": r"vertical\w*|9:16|16:9|9 ?(?:x|by|\u00d7) ?16|4:5|1:1|portrait|landscape"
    r"|horizontal\w*|widescreen|aspect(?:[ -]ratio)?|square|upright|orientation|reels?|stories"
    r"|tall|mobile|phones?",
    "captions": r"caption\w*|subtitl\w*|subs|cc|closed[ -]captions?|on[ -]screen text"
    r"|text on (?:the )?screen|burn(?:ed|t)?[ -]in",
    "loudnorm": r"loud\w*|normali[sz]\w*|lufs|volume|audio|sound\w*|level\w*|quiet\w*"
    r"|balanc\w*|even(?:ed)? (?:\w+ )?out|mix\w*|db",
    "transition": r"transition\w*|(?:cross[ -]?)?fad(?:e|es|ed|ing)|crossfad\w*|dissolv\w*"
    r"|wipes?|(?:hard|straight|plain|simple|jump)[ -]cuts?|cuts? between|joins?|smooth\w*"
    r"|abrupt\w*",
    "smart_tail": r"smart\w*|tails?|endings?|ends?|ended|finish\w*|abrupt\w*|natural\w*"
    r"|ring(?:s|ing)?[ -]?outs?|play(?:s|ing)? out|breathe|trail\w*|cut short"
    r"|too (?:early|soon)|mid-\w+",
    "speech_aware": r"speech\w*|aware|speak\w*|spoken|talk\w*|sentences?|words?|dialogue"
    r"|voices?|mid[ -](?:sentence|word|speech)|cut(?:s|ting)? (?:\w+ )?off",
}
# a hyphen is no word's edge here: "speech-aware" names speech_aware, "smart-tails" smart_tail
_FIELDS = {k: re.compile(rf"(?<!\w)(?:{w})(?!\w)", re.I) for k, w in _FIELD_WORDS.items()}
# Words that leave the settings to the model: a platform ("for tiktok", "youtube shorts"), the
# settings as a whole ("the export settings", "the best options"), or an earlier turn ("what
# you suggested", "same as before", "yes, and make it vertical"): its settings are not in this
# message
_OPEN_OUTPUT = re.compile(
    r"(?<![\w-])(?:tik[ -]?tok|shorts|instagram|insta|youtube|platforms?|settings?|options?"
    r"|presets?|suggest\w*|mention\w*|recommend\w*|propos\w*|before|last (?:time|one)"
    r"|same as|yes|yeah|ok(?:ay)?|sure)(?![\w-])",
    re.I,
)
# A message (or part of it) in another language, whose setting words the English words above
# miss ("vertical, mit Untertiteln"): a letter outside ASCII, or a common function word of
# German, French, Spanish, Italian, Dutch or Portuguese, whole ("con" and "com" as words only)
_OTHER_LANGUAGE = re.compile(
    r"[^\W\d_a-zA-Z]|(?<![\w-])(?:mit|und|ohne|bitte|avec|sans|pour|con|sin|para|senza|met"
    r"|zonder|com|sem)(?![\w-])",
    re.I,
)


def named_settings(text: str) -> tuple[str, ...] | None:
    """:attr:`Intent.settings` as the English words read them: every field when the message
    leaves the settings to the model or an earlier turn (:data:`_OPEN_OUTPUT`), so beside a
    model's names nothing is left out (a model names vertical for "for tiktok"); else
    :func:`output_fields`, sorted."""
    if _OPEN_OUTPUT.search(text):
        return tuple(sorted(_FIELDS))
    named = output_fields(text)
    return tuple(sorted(named)) if named else None


def output_fields(text: str) -> frozenset[str] | None:
    """The set_output fields (``ops.OUTPUT_FIELDS``) an English message names, by their words
    (:data:`_FIELD_WORDS`: "vertical", "subtitles", "loudness", "fade", "smart tails",
    "speech-aware" and the like; "no captions" names captions too), for the turn to drop
    others from a set_output op (#1821). None when it names none (another language, or no
    setting), leaves the settings to the model or an earlier turn (:data:`_OPEN_OUTPUT`: a
    platform, "the export settings", "what you suggested") or is in part in another language
    (:data:`_OTHER_LANGUAGE`): then no field is dropped. :attr:`Intent.settings` with no model
    reading of them; beside one, the names it adds (:func:`merge`)."""
    if _OPEN_OUTPUT.search(text) or _OTHER_LANGUAGE.search(text):
        return None
    named = frozenset(k for k, words in _FIELDS.items() if words.search(text))
    return named or None


# A color change the color op makes (#1410): the color or its grade, saturation, a tint or cast,
# a picture too blue (or another hue), the white balance, a washed-out look, a dull, flat or faded
# look of the picture ("flat footage", "the footage is dull", "the colours look faded": dull,
# flat or faded only after a picture noun, washed after any "looks"), the underwater mode.
# Not "colour commentary", "colorful" or "coloured smoke", nor a dull or flat edit or part of it
# ("remove the dull bits", "too flat, add more action", "this clip looks dull", "the intro looks
# dull"; "it looks dull" is the intent reader's to settle, #1478), a grade that is no color ("a steep grade",
# "top-grade") or underwater footage ("add the underwater clips"); a LUT is no op of the chat.
# Warmer, cooler or brighter are none either: the op only fixes or turns off the color.
# The other languages (#1410, a local model needs the rule to propose the op) are only the
# color nouns, in :data:`_COLORS_OTHER`.
_COLORS = re.compile(
    r"(?<![\w-])(?:colou?rs?(?![\w-]|[^\S\n]+comment\w*)|colou?r(?:[ -]?grad\w*|[ -]?correct\w*)"
    r"|grading|regrad\w*|grade (?:it|them|the (?:footage|video|clips?|shots?))"
    r"|(?:de|over|under)?saturat\w*|tint(?:s|ed)?|white[ -]balance|washed[ -]out"
    r"|look(?:s|ing)?(?: a bit| so| too| very| really)? washed"
    r"|(?:dull|flat|faded) (?:footage|look|image|picture|colou?rs?)"
    r"|(?:footage|video|image|picture|colou?rs?|sky|water) (?:is|are|looks?|seems?)"
    r"(?: a bit| so| too| very| really)? (?:dull|flat|faded|washed)"
    r"|(?:fix|redo|change|adjust|tweak|undo|remove|drop) (?:the |this )?grade"
    r"|(?:colou?r|blue|green|yellow|orange|red|purple|pink|magenta) cast"
    r"|too (?:blue|green|yellow|orange|red|purple|pink|magenta)"
    r"|underwater (?:mode|grad\w*|correction|look|setting))(?![\w-])",
    re.I,
)


# The color nouns of other languages: German Farbe, Farben and Farb- compounds (Farbkorrektur,
# Farbton; not farbenfroh or farbig, colorful), French couleur(s), Spanish color(es), Portuguese
# cores (not the bare cor, a word in other languages), Dutch kleur(en), Italian colore and
# colori. English "colour commentary" stays no color ask; "color" alone is English too.
_COLORS_OTHER = re.compile(
    r"(?<![\w-])(?:farben?(?![\w-])|farb(?!en\w|ig)\w+|couleurs?(?![\w-]|[^\S\n]+commentaire)"
    r"|colores|cores|kleur(?:en)?|colore|colori)(?![\w-])",
    re.I,
)

# Japanese color words, in their own pattern: \w holds kana and kanji, so the guards above
# would block them. No bare 色 (景色, 色々), nor 色が, 色を or 色は after 景, 音, 顔, 特 or 出.
_COLORS_JA = re.compile(r"カラー|色味|色合い|色調|(?<![景音顔特出])色[がをは]")


def colors(text: str) -> bool:
    """Whether a message asks for a color change the color op makes (:data:`_COLORS`, English;
    :data:`_COLORS_OTHER` and :data:`_COLORS_JA`, only the color words of other languages);
    negated too ("no color correction" turns it off). Such a turn gets a late rule for the color
    op (``prompting.color_rule``) and counts as asking for an edit."""
    return bool(_COLORS.search(text) or _COLORS_OTHER.search(text) or _COLORS_JA.search(text))


# A request to rename or name clips (#1712): English rename, retitle or relabel (not of the
# project or a file), "name it" (not a file name), "call clip 3 arrival", "call this one
# 'arrival'", "label m3 as arrival", "give the clips better names", "change the clip names"
# ("the new names are fine" and "keep the new names" ask nothing), and the rename words of other
# languages (German umbenennen, benennen and "ändere die Namen", French renommer, Spanish
# renombrar and "cambia los nombres", Portuguese renomear, Dutch hernoemen, Italian
# rinominare; not French renommée or Spanish renombre, fame). Every repeat is bounded.
_NAMES = r"(?:names?|titles?|labels?)"
_NAME_ADJ = r"(?:better|new|good|nicer|clearer|shorter|proper|descriptive|funnier|real|other)"
# Not the on-screen text or its look: "a new title card", "the titles on screen", "the label
# colours" (#1712)
_NOT_NAMES = r"(?!\s+(?:cards?|on[\s-]+screen|colou?rs?|fonts?|sizes?|styles?)\b)"
_RENAMES = re.compile(
    r"(?<![\w-])(?:(?:re-?nam(?:e|es|ed|ing)|retitl\w*|relabel\w*)"
    r"(?![^\S\n]+(?:(?:my|the|this|that|your|our)[^\S\n]+)?(?:projects?|files?|folders?|videos?"
    r"|exports?|final)\b)"
    r"|name\s+(?:it|this|that|them|the|each|every|all|clips?|m\d+)\b(?!\s+[\w-]+\.\w{2,4}\b)"
    # not an order or a time: "call clip 3 first", "call m3 at 2 min"
    r"|call\s+(?:(?:the\s+\w+\s+)?clip(?:\s+\d+)?|m\d+)\b"
    r"(?!\s+(?:\d+\s+)?(?:first|last|next|at|after|before|to)\b)"
    r"|call\s+(?:it|this|that|them)(?:\s+(?:one|clip))?(?=\s+[\"'\u201c\u2018])"
    r"|label\s+(?:it|this|that|them|m\d+|clip\s+\d+|the\s+\w+\s+clip)\s+as\b"
    r"|give\s+(?:(?:the|each|every|all|my|these|those)\s+)?(?:\w+\s+)?(?:clips?|moments?|it|them|m\d+)"
    rf"\s+(?:(?:a|some|their|its)\s+)?(?:{_NAME_ADJ}\s+)?{_NAMES}{_NOT_NAMES}"
    r"|(?:want|need|suggest|come\s+up\s+with|pick|find|write|use)\s+(?:some\s+)?"
    rf"{_NAME_ADJ}\s+(?:clip\s+)?{_NAMES}{_NOT_NAMES}"
    r"|(?:change|fix|update|edit|improve|redo)\s+(?:(?:the|their|its)\s+)?(?:clips?['\u2019]?\s+)?"
    rf"{_NAMES}{_NOT_NAMES}"
    r"|umbenenn\w*|umbenannt\w*|benenn\w*|(?:änder|aender)\w*\s+(?:die\s+)?(?:clip-?)?(?:namen|titel)"
    r"|renomm(?!ée)\w*|renombr(?!es?(?![\w-]))\w*|cambi\w*\s+(?:los\s+|i\s+)?(?:nombres|nomi)"
    r"|renome\w*|hernoem\w*|rinomin\w*)(?![\w-])",
    re.I,
)
# Japanese, not negated (名前を変えないで: leave the names)
_RENAMES_JA = re.compile(
    r"(?:リネーム|改名|クリップ名を(?:変更|変え)|名前を(?:変更|変え|かえ|付け|つけ))(?!し?な[いく])"
)


def renames(text: str) -> bool:
    """Whether a message asks to rename or name clips (:data:`_RENAMES`, :data:`_RENAMES_JA`),
    not negated ("don't rename them"). Such a turn gets a late rule for the rename op
    (``prompting.rename_rule``) and counts as asking for an edit."""
    return _wanted(_RENAMES, text) or bool(_RENAMES_JA.search(text))


def names_one_clip(text: str) -> bool:
    """Whether ``text`` names one clip anywhere ("m3", "clip 3", "the second clip", "the last
    clip"): a time to cut is then that clip's (:func:`cut_seconds` reads none)."""
    return bool(_ONE_CLIP.search(text))


# A word that lengthens or goes clip by clip: no cut is read from a message with one ("trim m3
# and add 30 s", "trim 5 s from each clip")
_NOT_A_CUT = re.compile(
    r"\b(?:add|adds|added|extra|another|more|plus|extend\w*|lengthen\w*|longer|each|every|per)\b",
    re.I,
)


# The edge a cut of time comes off, as the model reads change_from ("trim the first 5 minutes": 300
# s off the start, "trim the last minute": 60 s off the end): before the length cut, or with no
# number before one minute or second, not more ("the last minute and a half", "the first minute
# or two")
_CUT_EDGE = re.compile(r"\bthe\s+(?:(first|opening)|last|final|closing)\s+$", re.I)
_CUT_EDGE_ONE = re.compile(
    r"\bthe\s+(?:(first|opening)|last|final|closing)\s+(?:(minute|min)|second|sec)\b"
    rf"(?!\s+(?:and|or)\s+(?:a\s+half\b|two\b|three\b|\d|{_NUM}{_UNIT}))",
    re.I,
)
# A part of the video after the edge's length: the first 5 minutes of a part, not of the whole
# edit ("of the intro", "in the second half", "out of the middle part"; not "of the video")
_EDGE_OF_PART = re.compile(
    r"\s+(?:of|in|from|out\s+of)\s+"
    rf"(?!(?:the|this|that|my|our|your)\s+(?:whole\s+|entire\s+|full\s+)?{_VIDEO}\b|it\b)",
    re.I,
)
# The clause an edge is read in ("keep the last minute, trim the rest", "keep the first 5 minutes
# and trim the rest": the edge is the keep's, not the trim's)
_EDGE_CLAUSE = re.compile(r"[,;:.!?]|\b(?:and|then|but|instead|rather)\b", re.I)
_KEEPS = re.compile(r"\bkeep\w*\b", re.I)
# A remove, delete or drop verb right before an edge of the whole edit: time off that edge, with
# the removal still asked ("remove the first 5 minutes", "drop the last minute"; #1839)
_REMOVE_VERB = r"\b(?:remov(?:e|es|ing)|delet(?:e|es|ing)|drop(?:s|ping)?)\b"
_REMOVES_EDGE = re.compile(
    rf"{_REMOVE_VERB}\s+(?:(?:just|only)\s+)?the\s+(?:first|opening|last|final|closing)\s+"
    rf"(?:{_NUM}{_UNIT}|(?:minute|min|second|sec)\b)",
    re.I,
)
# The verb that takes off a length: the last one before it (a trim or cut verb, or one of
# _REMOVES_EDGE's)
_CUT_VERB = re.compile(rf"\b(?:{_TRIM_VERBS}|cut(?:s|ting)?)\b|{_REMOVE_VERB}", re.I)
# Verbs that make an edge after them a part to shorten or tighten, not time off it ("shorten the
# first 5 minutes", "tighten the last minute"; #1839)
_SHORTENS = re.compile(r"(?:shorten|tighten)\w*", re.I)
# An edge after the length it takes off ("trim 10 s off the end", "cut 30 s from the beginning")
# ("trim 20 s from the start and the end" names both: none)
_EDGE_AFTER = re.compile(r"\s+(?:off|from)\s+the\s+(?:(start|beginning)|end)\b", re.I)
# Another edge named after it ("... and the end", "Same for the end", "? no, the start"): none
_OTHER_EDGE = re.compile(r"\b(?:start|beginning|end(?:ing)?)\b", re.I)


@state.register_cache
@lru_cache(maxsize=4)
def _removes_edge(text: str) -> re.Match[str] | None:
    """The first :data:`_REMOVES_EDGE` of ``text`` that is not negated (:func:`_verb_negated`),
    names no part of the video after it ("remove the first 5 minutes of the intro" removes, as
    before) and is the message's only removal ("remove the first 5 minutes and drop the crowd
    shot" removes a clip too: no cut), else None. The removals are found once, so a long message
    with many edges stays linear."""
    edges = list(_REMOVES_EDGE.finditer(text))
    if not edges:
        return None
    removals = [r.start() for r in _REMOVES.finditer(text) if not _negated(text, r.start())]
    for m in edges:
        inside = bisect_left(removals, m.end()) - bisect_left(removals, m.start())
        if (
            not _verb_negated(text, m.start())
            and not _EDGE_OF_PART.match(text, m.end())
            and len(removals) == inside  # no removal besides this one
        ):
            return m
    return None


def _cut_verb(text: str, start: int) -> re.Match[str] | None:
    """The last :data:`_CUT_VERB` before ``start`` in ``text``, else None."""
    verbs = list(_CUT_VERB.finditer(text, 0, start))
    return verbs[-1] if verbs else None


def _not_cut(text: str, start: int, edge: bool) -> bool:
    """Whether the length at ``start`` (the "the" of its edge when ``edge``) is no time to take
    off: a negating word anywhere before its verb (:func:`_verb_negated`: "don't trim the first 5
    minutes", "I wouldn't trim 30 s"), or it is an edge after "shorten"
    or "tighten", a part to shorten ("shorten the first 5 minutes"; #1839)."""
    verb = _cut_verb(text, start)
    if verb is None:
        return False
    return _verb_negated(text, verb.start()) or (edge and bool(_SHORTENS.fullmatch(verb.group(0))))


def cut_seconds(text: str) -> float | None:
    """The seconds an English message asks to take off the sequence ("trim 30 seconds" 30, "cut
    2 minutes from the intro" 120, "trim the first 5 minutes" 300, "shorten it by 20 seconds"
    20, "trim 10 s off the end" 10), else None: only for a trim or cut verb (:func:`trims_time`)
    with no negating word before it (:func:`_verb_negated`: "don't trim 30 s", "no transitions
    and trim 30 s"; in doubt the model decides), or a removal right before an edge of the video ("remove
    the first 5 minutes", :data:`_REMOVES_EDGE`), with no other removal, no length of the video, no word that lengthens or goes clip by clip ("add",
    "longer", "each clip"), no clock time and exactly one length in English units that is
    neither a clip's ("10 s clips", "m3 by 10 s") nor a moment's place ("trim the clip at 3
    minutes"), and no clip named anywhere (:func:`names_one_clip`). It goes in that late rule, and a proposal that trims or removes instead gets
    a suggestion to shorten by it (``Proposing._cut_suggestion``). "The last minute" or "the
    first second" alone is one (:func:`cut_edge`). An edge after "shorten" or "tighten" is a part
    to shorten, no time to take off ("shorten the first 5 minutes": none, #1839)."""
    return _cut(text)[0]


def cut_edge(text: str) -> str | None:
    """Where the time :func:`cut_seconds` reads comes off the edit, as the model reads
    ``change_from``: :data:`START` for "the first" or "the opening" right before its length
    ("trim the first 5 minutes", "trim the first minute"), :data:`END` for "the last", "the
    final" or "the closing" ("trim the last 30 seconds", "trim the last minute"), else None (also
    when the words before it negate the edge, or another edge of the video is named:
    "trim the first 5 minutes and the last minute"). An edge right after the length counts too
    ("trim 10 s off the end", "cut 30 s from the beginning"; not "from the end of the intro").
    Without a reading of the model it makes
    the ``shorten`` send-back for a part named (``Proposing._outside_edge``, #1830)."""
    return _cut(text)[1]


def _edge_asked(text: str, start: int, end: int) -> bool:
    """Whether the edge of :func:`_cut` from ``start`` (its "the") to ``end`` (its length) is
    the cut's: a trim, cut or remove verb before it in its clause, no keep there, no negation and no part
    of the video after it ("of the intro")."""
    clause = _EDGE_CLAUSE.split(text[:start])[-1]
    return (
        bool(_CUT_VERB.search(clause))
        and not _KEEPS.search(clause)
        and not _negated(text, start)
        and not _EDGE_OF_PART.match(text, end)
    )


def _cut(text: str) -> tuple[float | None, str | None]:
    """(:func:`cut_seconds`, :func:`cut_edge`) of ``text``."""
    removes_edge = _removes_edge(text) is not None  # "remove the first 5 minutes" (#1839)
    if (
        not (trims_time(text) and (_TRIMS.search(text) or removes_edge))
        or (wants_removal(text) and not removes_edge)
        or target_seconds(text) is not None  # a length of the video ("cut it to 2 minutes")
        or not excludes_length(text)
        or _NOT_A_CUT.search(text)
        or _ANY_CLOCK.search(text)
        or names_one_clip(text)
    ):
        return None, None
    found = list(_NUM_UNIT.finditer(text))
    edges = list(_EDGE_UNIT.finditer(text))  # "the last minute": a length with no number
    if not found and len(edges) == 1:
        one = _CUT_EDGE_ONE.match(text, edges[0].start())
        # pauses asked: their rule stands ("trim the first minute, then tighten the rest")
        if (
            one is None
            or not _edge_asked(text, one.start(), one.end())
            or tightens(text)
            or _not_cut(text, one.start(), edge=True)
        ):
            return None, None
        return (60.0 if one.group(2) else 1.0), (START if one.group(1) else END)
    if len(found) != 1:
        return None, None
    m = found[0]
    before = text[max(0, m.start() - _LOOKBACK) : m.start()]
    minutes = m.group(2).lower().startswith("m")
    if (
        _CLIP_REF.search(before)
        or _AT_PLACE.search(before)
        or _PER_CLIP_AFTER.match(text, m.end())
        or (not minutes and _clips_before(before))
    ):
        return None, None
    seconds = _count(m.group(1)) * (60 if minutes else 1)
    edge = _CUT_EDGE.search(before, _last_words(before, 2))
    if _not_cut(text, m.start(), edge=edge is not None):
        return None, None
    after = _EDGE_AFTER.match(text, m.end())  # "trim 10 s off the end" (#1839)
    if (
        edge is None
        and not edges
        and after
        and not _EDGE_OF_PART.match(text, after.end())
        and not _OTHER_EDGE.search(text, after.end())
        and not _negated(text, m.start())  # "trim the intro, not 30 s off the end"
    ):
        return seconds, (START if after.group(1) else END)
    if (
        edge is None
        or edges
        or not _edge_asked(text, m.start() - len(before) + edge.start(), m.end())
    ):
        return seconds, None
    return seconds, (START if edge.group(1) else END)


def clip_seconds(text: str) -> float | None:
    """The length an English message gives one clip it names or each clip ("shorten the first
    clip to about 30 seconds" 30, "make each clip 3 s" 3, "make the clips about 5 s long" 5, "8
    seconds per clip" 8), else None: a length of the whole video wins, and a change ("5 s
    longer", "by 10 s", "trim 5 s"), a place ("the clip at 3 minutes") or a part taken off ("2 s
    from each clip") is no clip's length. Such a turn gets a late rule for ``shorten`` with
    ``to`` (``prompting.clip_rule``, #1369)."""
    return None if target_seconds(text) is not None else _clip_length(text)


def _clip_length(text: str) -> float | None:
    """:func:`clip_seconds` of a message with no length of the whole video."""
    if not _CLIP_LENGTH_HINT.search(text):  # no clip named, no "each": no clip's length
        return None
    one_clip = bool(_ONE_CLIP_HINT.search(text))
    for m in _NUM_UNIT.finditer(text):
        before = text[max(0, m.start() - _LOOKBACK) : m.start()]
        if (
            _CHANGE.search(before, _last_word(before))
            or _PLACE.search(before, _last_words(before, 2))
            or _CHANGE_AFTER.match(text, m.end())
            or _TAKEN_FROM.match(text, m.end())
            or _WHOLE_AFTER.match(text, m.end())
        ):
            continue
        seconds = _count(m.group(1)) * (60 if m.group(2).lower().startswith("m") else 1)
        if (
            (one_clip and _names_clip_before(before))
            or (
                (hit := _PER_CLIP_STRICT.search(before)) is not None
                and _CLIP_NOUN.search(hit.group(0))
            )
            or _EACH_AFTER.match(text, m.end())
            or (seconds < 60 and _clips_before(before))
        ):
            return seconds
    return None


def advice_by_default(text: str) -> bool:
    """Whether :func:`asks_advice` reads ``text`` as advice only because it is a question with
    no English word either way: no advice word opens it and no edit word is in it (a polite
    request in another language, "Kannst du ...?", reads so). The model may overrule that
    (:func:`merge`)."""
    text = text.rstrip()
    return (
        ends_question(text)
        and not _ADVICE.match(text)
        and not _EDIT_ASK.search(text)
        and not _EDIT_LEAD.search(text)
        and not colors(text)
    )


@dataclass(frozen=True)
class Intent:
    """What a user message asks for, read once per turn. ``edit`` is the raw edit-word check
    (an export setting named, :func:`outputs`, counts): an advice question cancels it where a
    turn uses it (``Turn._asks_edit``), not here.

    ``trim_excluded`` (:func:`excludes_removal`), ``advice_default`` (:func:`advice_by_default`),
    ``question`` (the message ends in a question mark) and ``asks`` (:func:`asks_question`) are the regexes' alone, for :func:`merge`; a
    model's reading leaves them false. ``output`` (:func:`outputs`) and the regexes' ``color``
    (:func:`colors`) also set ``edit``.

    The roles, read by the regexes in English and by the model in any language
    (:mod:`cutpoint.assistant.intent_reader`); the model's reading wins where it gives one, the
    regexes only switch a flag on beside it (:func:`merge`):

    - ``target_seconds`` and ``length_bound``: the whole video's length and how it bounds the
      sequence (:data:`BOUNDS`; ``exactly`` is checked as about). A window the model read both
      ends of ("between 2 and 3 minutes") is ``target_seconds`` to ``max_seconds`` with
      :data:`BETWEEN`.
    - ``length_change``: seconds to add to the whole edit (:func:`length_change`; the regexes
      also read "30 s shorter" as a negative one), and ``change_factor``: a share of its length
      ("half that", 0.5; the model's alone). The turn makes either a ``target_seconds`` from the
      planned length (:meth:`with_length`), so the model does no sums (#1787).
    - ``cut_seconds`` (:func:`cut_seconds`; the model's time taken off) and ``cut_from``: where
      it comes off the edit (:data:`START`, :data:`END`; None: anywhere), for ``shorten``;
      ``trims_time`` (:func:`trims_time`) says time is taken off, with or without an amount.
    - ``clip_seconds`` (:func:`clip_seconds`): one clip's or each clip's length.
    - ``keep_range`` (:func:`kept_range`) and ``cut_range`` (the model's alone): a part of the
      edit (edit seconds) to keep or to cut; ``names_part`` (:func:`names_part`, or a range or a
      cut at an end the model read) says a length of the message names a part of the video.
    - ``tightens`` (:func:`tightens`) and ``every_pause`` (:func:`every_pause`): the pauses;
      ``pauses_clips`` (the model's alone, #1462): ``all`` when they come out of every clip,
      ``named`` when the message names the clips, None when not read.
    - ``shorter`` (:func:`asks_shorter`, or the model's ``length_direction``, #1833): a shorter
      whole edit asked with no amount (an amount makes a target); ``longer`` (the model's) a
      longer one, read but used by nothing yet.
    - ``output`` (:func:`outputs`) and ``renames`` (:func:`renames`): an export setting, names.
    - ``by_talk`` (the model's alone, #1870): clips chosen by what is said, for ``best_talk``:
      ``new`` for an edit of them, ``add`` to add them to the sequence, None otherwise.
    - ``adds`` (:func:`asks_add`, or the model's ``clips`` add or add_one): clips asked in, which
      may make a shorter edit longer (#1852); ``keeps`` (the model's ``clips`` kept): only some
      of the clips there stay, which may remove half of them (#1855).
    - ``settings`` (:func:`named_settings`, or the model's): the export settings the message
      names (``ops.OUTPUT_FIELDS``, sorted), for the turn to leave the others out of a
      set_output op (#1821); None when it names none or leaves them to the model.

    ``remove`` and ``clear`` unlock the removal guards; ``clear_model`` is a clear the model read
    and the regexes did not: it never lets the model's own proposal remove every clip, but code
    may offer that removal for the user to apply. ``mix`` is the model's alone (#1478).
    ``unread`` names the fields a model's reply left out, or the numbers it gave as null (keys
    of :data:`~cutpoint.assistant.intent_reader.SCHEMA`): :func:`merge` takes the regexes' there."""

    target_seconds: float | None = None
    edit: bool = False
    advice: bool = False
    remove: bool = False
    clear: bool = False
    mix: bool = False
    dialogue: bool = False
    names_part: bool = False
    advice_default: bool = False
    question: bool = False
    asks: bool = False
    trim_excluded: bool = False
    trims_time: bool = False
    cut_seconds: float | None = None
    clip_seconds: float | None = None
    tightens: bool = False
    every_pause: bool = False
    pauses_clips: str | None = None
    output: bool = False
    color: bool = False
    renames: bool = False
    length_bound: str = ABOUT
    length_change: float | None = None
    keep_range: tuple[float, float] | None = None
    max_seconds: float | None = None
    change_factor: float | None = None
    cut_from: str | None = None
    cut_range: tuple[float, float] | None = None
    clear_model: bool = False
    shorter: bool = False
    longer: bool = False
    by_talk: str | None = None
    adds: bool = False
    keeps: bool = False
    settings: tuple[str, ...] | None = None  # sorted; a tuple, as unread
    unread: tuple[str, ...] = ()  # sorted; a tuple, so the intent stays JSON-friendly

    def with_length(self, length: float) -> Intent:
        """This intent with its ``length_change`` or ``change_factor`` made a target: about
        ``length`` (the sequence's planned length, seconds) plus the change, or times the factor,
        so the fit rule, the send-back and Auto-fill read it as any length asked and the model
        does no sums (#1787); the change stays, for the window of
        :class:`~cutpoint.assistant.proposing.Proposing`. As it is without either, with a target
        already, or when it leaves nothing."""
        if self.target_seconds is not None:
            return self
        if self.length_change is not None:
            target = round(length + self.length_change, 1)
        elif self.change_factor is not None:
            target = round(length * self.change_factor, 1)
        else:
            return self
        if target <= 0:
            return self
        return replace(self, target_seconds=target, length_bound=ABOUT)

    def fit_seconds(self, length: float) -> float | None:
        """The length to fit a sequence of ``length`` seconds to: ``target_seconds``, or for a
        window (:data:`BETWEEN`) its nearer end, None inside it; None without a target. Within
        fit_to's tolerance (:func:`~cutpoint.assistant.amounts.tolerance`) under the shorter end
        is inside: fit_to would refuse that as already there."""
        target, high = self.target_seconds, self.max_seconds
        if not target:
            return None
        if self.length_bound != BETWEEN or high is None:
            return target
        if length < target - tolerance(target):
            return target
        return high if length > high else None

    @classmethod
    def from_regex(cls, text: str) -> Intent:
        """The intent of ``text`` read by the English regexes of this module."""
        length = length_ask(text)
        cut, cut_from = _cut(text)
        return cls(
            target_seconds=length[0] if length else None,
            length_bound=length[1] if length else ABOUT,
            # a length of the whole video wins over a change to it
            length_change=None if length else _read_change(text),
            edit=edits(text) or outputs(text) or colors(text) or renames(text),
            advice=asks_advice(text),
            remove=wants_removal(text),
            clear=wants_clear(text),
            dialogue=names_dialogue(text),
            names_part=names_part(text),
            advice_default=advice_by_default(text),
            question=ends_question(text),
            asks=asks_question(text),
            trim_excluded=excludes_removal(text),
            trims_time=trims_time(text),
            cut_seconds=cut,
            cut_from=cut_from,
            # a length of the whole video wins (clip_seconds), read once
            clip_seconds=None if length else _clip_length(text),
            tightens=tightens(text),
            every_pause=every_pause(text),
            output=outputs(text),
            color=colors(text),
            renames=renames(text),
            keep_range=kept_range(text),
            shorter=asks_shorter(text),
            adds=asks_add(text),
            settings=named_settings(text),
        )


def fits(read: Intent) -> bool:
    """Whether ``fit_to`` can make the length ``read`` asks: false for a change to it
    (:attr:`Intent.length_change`) within fit_to's own tolerance
    (:func:`cutpoint.assistant.amounts.tolerance`), which it would refuse as already there; the
    rules and send-backs then do not name it (#1787)."""
    change, target = read.length_change, read.target_seconds
    return not (change is not None and target and abs(change) <= tolerance(target))


def time_tokens(text: str) -> tuple[list[float], list[float]]:
    """The clocks of ``text`` in seconds ("1:30": 90) and its other numbers as written ("2分",
    "1,5 minutos": 2, 1.5), in order. Digits only, so any language; a number in words is
    none."""
    clocks = []
    for m in _ANY_CLOCK.finditer(text):
        minutes, seconds = m.group().split(":")
        clocks.append(int(minutes) * 60.0 + int(seconds))
    numbers: list[float] = []
    run = ""
    for ch in _ANY_CLOCK.sub(" ", text) + " ":
        if ch.isdigit() or (ch in ".," and run[-1:].isdigit()):
            run += ch
            continue
        if run:
            with contextlib.suppress(ValueError):  # "1.5.2" is no number
                numbers.append(float(run.rstrip(".,").replace(",", ".")))
        run = ""
    return clocks, numbers


def _times(text: str) -> list[float]:
    """Every time :func:`time_tokens` finds, in seconds: a clock, a number as seconds or
    minutes."""
    clocks, numbers = time_tokens(text)
    return [*clocks, *numbers, *(n * 60 for n in numbers)]


def states_end(text: str, start: float, end: float) -> bool:
    """Whether ``text`` gives the end of a range from ``start`` to ``end`` (seconds), within half
    a second: a clock there ("1:00 to 1:30"), a number there in seconds or minutes ("2分から3分",
    "the first 5 minutes"), or ``start`` plus one ("30 seconds from 1:00"). An end the model
    made up has none: "lösche den Clip bei 1:30" names one clip's time, not 1:30 to 2:00
    (#1462)."""
    lengths = _times(text)
    ends = [*lengths, *(start + n for n in lengths)]
    return any(abs(end - x) <= 0.5 for x in ends)


def names_one_time(text: str, start: float, end: float) -> bool:
    """Whether a range from ``start`` to ``end`` read in ``text`` is one time that names a clip:
    the message has one time token (:func:`time_tokens`), the range starts there (within half a
    second) and the message does not give its end (:func:`states_end`). "lösche den Clip bei
    1:30" (1:30 to 2:00, #1462) is; "cut the first thirty seconds" (no token) and "cut 1:00 to
    1:30" (two) are not. A range from one token for a length in words ("cut from 1:00 for
    thirty seconds") is too: a known limit."""
    clocks, numbers = time_tokens(text)
    if len(clocks) + len(numbers) != 1:
        return False
    return any(abs(start - x) <= 0.5 for x in _times(text)) and not states_end(text, start, end)


def merge(regex: Intent, model: Intent | None) -> Intent:
    """``regex`` (:meth:`Intent.from_regex`) joined with the model's reading
    (:mod:`cutpoint.assistant.intent_reader`; None: no reading, the regexes' alone).

    The regexes are the fallback, frozen (#1749): once the model answered they may only switch a
    flag on; they never set, change or veto a number, a range or a part. The model's
    reading wins for every number and role it gives (#1787): the length, its bound and window;
    the change and the factor; the time taken off and where; a clip's length; the range kept or
    cut; the pauses, the names and a longer length with no amount (``length_direction``,
    #1833). Once its reply gives any number or range, a number or range it gave as null or left
    out is none ("the video is 2 minutes long, make the first clip 30 s": no length); only a
    reply with no number at all leaves the regexes' numbers there ("no shorter than a minute"
    read with no number keeps the regexes' length and bound), and a field
    :attr:`Intent.unread` names leaves the regexes' value. A change or a factor takes the place
    of a length, so the turn works it out from the planned length (:meth:`Intent.with_length`).
    ``names_part`` and ``trims_time`` go with the numbers: the model's once it gave one ("make it
    only 2 to 3 minutes" names no part, #1807); with no number, the regexes' (``trims_time``
    either's: the model reads no time taken off without an amount).

    A flag (``edit``, ``dialogue``, ``color``, ``output``) is set when either sets it (a model's
    false means "not said": "turn off smart tails" still sets an export setting), and so is
    ``shorter`` (#1833): the model's ``length_direction`` of shorter, or the English
    :func:`asks_shorter`; its none or longer does not undo the regexes'. A longer the model read
    beside the regexes' shorter leaves both set; :func:`asks_shorter` is false whenever the
    message says "longer", so the two do not meet in practice. The exceptions:

    - mix and by_talk: the model's alone (#1478, #1870); clips added to a sequence the message
      clears, whoever read that, are a new edit of them;
    - adds and keeps: the model's alone (its ``clips``), the regexes' only when its reply left
      ``clips`` out: "make it shorter, I didn't ask you to add clips" asks no add (#1855);
    - pauses_clips: the model's alone (#1462), None beside the regexes' pauses (its reply left
      ``pauses`` out);
    - pauses with time taken off (a time, a shorter change or share; not a length asked): the
      regexes', so pauses_clips is None: "tighten it by 20 s" is a shorten (#1462);
    - settings: the model's names, to which the regexes' may only add (a setting kept that
      nobody named costs less than one lost; a platform or the settings as a whole name every
      one, :func:`named_settings`); none when the model names none, the regexes' when its reply
      left ``settings`` out;
    - advice: when the regexes read it only from the question mark (``advice_default``) and the
      model reads an edit and no advice, it is no advice ("Kannst du ...?" asks for a change);
      when the regexes read an export or color setting and no advice, the model's advice does not
      count ("don't normalize the loudness" asks for a change, #1478), but a message that ends in
      a question mark is left to the model's reading ("Ist die Farbe ok?"); a question the regexes
      read as advice stays advice;
    - removal and clearing: none counts, the regexes' or the model's, when the model read a
      range: "cut out 1:00 to 1:30" takes time off, it removes no clip (#1462). The model's count
      only when the message also has no English trim, cut or shorten verb and no length an
      English rule set aside (``trim_excluded``): "trim the first 5 minutes" removes no clip
      either. A removal in another language ("lösche den Clip bei 1:30") still counts. A clear
      only the model read is ``clear_model``: it never opens the guard against removing every
      clip, which only the regexes' ``clear`` does.

    ``advice`` still cancels ``edit`` where a turn uses them."""
    if model is None:
        return regex

    def given(*keys: str) -> bool:
        return not any(key in model.unread for key in keys)

    target, bound, high = regex.target_seconds, regex.length_bound, regex.max_seconds
    if given("target_seconds"):
        target, high = model.target_seconds, model.max_seconds
        # a bound the reply left out is the regexes' ("under 2 minutes"); a window is the model's
        if given("length_bound") or model.length_bound == BETWEEN:
            bound = model.length_bound
    change, factor = regex.length_change, regex.change_factor
    cut, cut_from = regex.cut_seconds, regex.cut_from
    if given("change_seconds"):
        change, cut = model.length_change, model.cut_seconds
        cut_from = model.cut_from
        # a change the model gave takes the place of the regexes' length ("make it 30 seconds
        # less": 30, -30), and of its own length of the same size ("30 Sekunden kürzer")
        size = model.length_change if model.length_change is not None else model.cut_seconds
        if size is not None and (not given("target_seconds") or target == abs(size)):
            target, bound, high = None, ABOUT, None
    if given("change_factor"):
        factor = model.change_factor
    if change is not None or factor is not None:
        target, bound, high = None, ABOUT, None
    if change is not None:
        factor = None
    keep, cut_range = regex.keep_range, regex.cut_range
    if given("range_action", "range_from", "range_to"):
        keep, cut_range = model.keep_range, model.cut_range
    tightens, every = regex.tightens, regex.every_pause
    # time taken off is the amount of a tighten ("tighten it by 20 s"): a shorten, as the
    # regexes read it (:func:`tightens`), not the pauses; a length asked keeps them (#1462)
    off_time = cut is not None or (change or 0) < 0 or (factor or 1) < 1
    if given("pauses") and not off_time:
        tightens, every = model.tightens, model.every_pause
    # the model's numbers stand once it gave one: the part and the time taken off go with them
    # (#1807); a reply with no number leaves the regexes' numbers, and theirs with them
    numbered = any(
        n is not None
        for n in (
            model.target_seconds,
            model.length_change,
            model.cut_seconds,
            model.change_factor,
            model.clip_seconds,
            model.keep_range,
            model.cut_range,
        )
    )
    part = model.names_part if numbered else regex.names_part
    trims = model.trims_time if numbered else regex.trims_time or model.trims_time
    renames = model.renames if given("rename") else regex.renames
    longer = model.longer if given("length_direction") else regex.longer
    clip = model.clip_seconds if given("clip_seconds") else regex.clip_seconds
    overruled = regex.advice_default and model.edit and not model.advice
    setting = (regex.output or regex.color) and not regex.advice and not regex.question
    advice = False if overruled else regex.advice or (model.advice and not setting)
    # a range the model read takes time off: no remove or clear, the regexes' or its own, removes
    # a clip ("cut out 1:00 to 1:30", #1462, #1787); an English trim holds back only the model's
    ranged = model.keep_range is not None or model.cut_range is not None
    off = regex.trim_excluded or ranged
    clear = regex.clear and not ranged
    by_talk = model.by_talk
    if by_talk == "add" and (clear or (model.clear and not off)):
        by_talk = "new"
    adds, keeps = (model.adds, model.keeps) if given("clips") else (regex.adds, regex.keeps)
    settings = regex.settings
    if given("settings"):
        named = set(model.settings or ()) | set(regex.settings or ())
        settings = tuple(sorted(named)) if model.settings else None
    return Intent(
        target_seconds=target,
        edit=regex.edit or model.edit,
        advice=advice,
        remove=(regex.remove and not ranged) or (model.remove and not off),
        clear=clear,
        mix=model.mix,
        dialogue=regex.dialogue or model.dialogue,
        names_part=part,
        advice_default=regex.advice_default and not overruled,
        question=regex.question,
        asks=regex.asks,
        trim_excluded=regex.trim_excluded,
        trims_time=trims,
        cut_seconds=cut,
        clip_seconds=clip,
        tightens=tightens,
        every_pause=every,
        pauses_clips=model.pauses_clips if given("pauses") and not off_time else None,
        output=regex.output or model.output,
        color=regex.color or model.color,
        renames=renames,
        length_bound=bound,
        length_change=change,
        keep_range=keep,
        max_seconds=high,
        change_factor=factor,
        cut_from=cut_from,
        cut_range=cut_range,
        clear_model=not regex.clear and model.clear and not off,
        shorter=regex.shorter or model.shorter,
        longer=longer,
        by_talk=by_talk,
        adds=adds,
        keeps=keeps,
        settings=settings,
    )
