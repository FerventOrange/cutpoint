"""HUD text normalised for comparisons, in any script (#1085, A137)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

_SPACES_RE = re.compile(r"\s+")
_NOT_ASCII_ALNUM_RE = re.compile(r"[^A-Z0-9 ]")


def alnum_words(text: str) -> str:
    """The letters and digits of ``text`` in any script, upper-case, with every other run of
    characters as one space and none at either end ("Kip_V2 (x)" -> "KIP V2 X").

    ASCII text gives upper-case A-Z and 0-9 as it always did. In other text the letters and
    digits are NFKC-normalised, so the fullwidth, superscript and circled digits OCR can read are
    plain ("²" "2", "①" "1"), then case-folded and upper-cased, so "é" and "É" are one and "ß"
    is "SS". Combining marks (Unicode category M, the vowel signs of "हिन्दी") stay. Symbols
    go before NFKC, so "Kip™" is "KIP", not "KIPTM".
    """
    if text.isascii():
        return _SPACES_RE.sub(" ", _NOT_ASCII_ALNUM_RE.sub(" ", text.upper())).strip()
    return _alnum_words_any(text)


def _alnum_words_any(text: str) -> str:
    """:func:`alnum_words` for any text (the ASCII rule is a fast path of it)."""
    kept = _spaced(unicodedata.normalize("NFC", text))
    return " ".join(_spaced(unicodedata.normalize("NFKC", kept).casefold().upper()).split())


def _spaced(text: str) -> str:
    """``text`` with each character that is no letter, digit or combining mark as a space; a mark
    after a space or at the start has nothing to attach to and is a space too."""
    out: list[str] = []
    for c in text:
        if c.isalnum() or (unicodedata.category(c).startswith("M") and out and out[-1] != " "):
            out.append(c)
        else:
            out.append(" ")
    return "".join(out)


def notice_letters(text: str) -> bool:
    """The OCR layer's rule for an unknown notice line, shared by the notice regions, the feed
    rows' notices and discovery (#1085 A339): 4 or more letters, 60% of the characters (spaces
    left out)."""
    n = sum(ch.isalpha() for ch in text)
    return n >= 4 and n >= 0.6 * len(text.replace(" ", ""))


def is_mark(c: str) -> bool:
    """Whether ``c`` is a combining mark (Unicode category M: an accent, the vowel signs of
    "हिन्दी"), which belongs to the letter before it."""
    return unicodedata.category(c).startswith("M")


# The scripts written without spaces between words (#1095): Han (with its radicals and the
# iteration marks), Hiragana, Katakana, Thai, Lao, Myanmar and Khmer. Hangul is spaced and is
# not here.
_UNSPACED = (
    (0x0E00, 0x0EFF),  # Thai, Lao
    (0x1000, 0x109F),  # Myanmar
    (0x1780, 0x17FF),  # Khmer
    (0x19E0, 0x19FF),  # Khmer symbols
    (0x2E80, 0x2FDF),  # CJK and Kangxi radicals
    (0x3005, 0x3007),  # the iteration mark, closing mark and number zero
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x31F0, 0x31FF),  # Katakana phonetic extensions
    (0x3400, 0x4DBF),  # CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xA9E0, 0xA9FF),  # Myanmar extended B
    (0xAA60, 0xAA7F),  # Myanmar extended A
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFF66, 0xFF9F),  # halfwidth Katakana
    (0x20000, 0x3FFFF),  # CJK extensions B and on
)


def is_unspaced(c: str) -> bool:
    """Whether ``c`` is a character of a script written without spaces (:data:`_UNSPACED`); a
    mark of one (a Thai vowel sign) is too, but belongs to the letter before it."""
    o = ord(c)
    return any(a <= o <= b for a, b in _UNSPACED)


def split_unspaced(text: str) -> str:
    """``text`` with each character of a script written without spaces (Han, Kana, Thai, Lao,
    Khmer, Myanmar), together with the marks after it, as a word of its own: "KIP击杀ALDER" is
    "KIP 击 杀 ALDER". Single spaces, none at either end; ASCII text is returned as it is."""
    if text.isascii():
        return text
    out: list[str] = []
    alone = False  # the last character that is no mark is unspaced: a word of its own
    for c in text:
        if is_mark(c):
            out.append(c)  # with the character before it
            continue
        if alone or is_unspaced(c):
            out.append(" ")
        out.append(c)
        alone = is_unspaced(c)
    return " ".join("".join(out).split())


def camel_split(text: str) -> str:
    """``text`` with a space at each camelCase step, a lower-case letter followed by an
    upper-case one, in any script ("TargetDestroyed" is "Target Destroyed", "ИгрокПобеда" is
    "Игрок Победа"); marks after the lower-case letter stay with it."""
    if text.isascii():
        return _CAMEL_RE.sub(" ", text)
    out: list[str] = []
    prev = ""  # the last character that is no mark
    for c in text:
        if c.isupper() and prev.islower():
            out.append(" ")
        out.append(c)
        if not is_mark(c):
            prev = c
    return "".join(out)


_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")


def _runs(text: str, keep: Callable[[str], bool]) -> list[tuple[int, int, int]]:
    """The runs of characters ``keep`` takes in ``text``, each with the marks after its
    characters, as (start, end, number of characters that are no mark)."""
    runs: list[tuple[int, int, int]] = []
    start, n = -1, 0
    for i, c in enumerate(text):
        if keep(c):
            if start < 0:
                start, n = i, 0
            n += 1
        elif is_mark(c) and start >= 0:
            continue
        elif start >= 0:
            runs.append((start, i, n))
            start = -1
    if start >= 0:
        runs.append((start, len(text), n))
    return runs


def letter_runs(text: str, n: int = 1) -> list[str]:
    """The runs of ``n`` or more letters in a row of ``text``, any script; a letter's marks
    belong to it and do not count, so "हिन्दी" is a run of 3 letters."""
    return [text[a:b] for a, b, k in _runs(text, str.isalpha) if k >= n]


def has_letter_run(text: str, n: int) -> bool:
    """Whether ``text`` has ``n`` letters in a row (:func:`letter_runs`)."""
    return any(k >= n for _, _, k in _runs(text, str.isalpha))


def alnum_tokens(text: str) -> list[tuple[int, int, str]]:
    """The runs of letters and digits of ``text`` (with their marks) as (start, end, form):
    where the run is in ``text`` and its :func:`alnum_words` form ("Straße" is "STRASSE")."""
    return [(a, b, alnum_words(text[a:b])) for a, b, _ in _runs(text, str.isalnum)]


def strip_accents(text: str) -> str:
    """``text`` without the accents of Latin, Greek and Cyrillic letters (the combining
    diacritical marks U+0300-U+036F; "JOSÉ" is "JOSE"). The vowel signs of Indic and Thai
    scripts stay."""
    if text.isascii():
        return text
    bare = "".join(c for c in unicodedata.normalize("NFD", text) if not _is_accent(c))
    return unicodedata.normalize("NFC", bare)


def _is_accent(c: str) -> bool:
    return 0x300 <= ord(c) <= 0x36F


def strip_accents_mapped(text: str) -> tuple[str, list[int] | None]:
    """``text`` without accents (:func:`strip_accents`), with where each of its characters is in
    ``text`` (None for ASCII text, which is returned as it is), so a match in it can be cut out
    of ``text`` as read. Only the characters that carry an accent change."""
    if text.isascii():
        return text, None
    out: list[str] = []
    at: list[int] = []
    for i, c in enumerate(text):
        if _is_accent(c):
            continue  # a decomposed accent: it goes with the letter before it
        parts = unicodedata.normalize("NFD", c)
        if any(_is_accent(x) for x in parts):
            c = unicodedata.normalize("NFC", "".join(x for x in parts if not _is_accent(x)))
        out.append(c)
        at += [i] * len(c)
    return "".join(out), at
