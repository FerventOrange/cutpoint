"""The transcript's laughter: :func:`cutpoint.transcribe.laughter_hits` and
:func:`cutpoint.transcribe.is_laugh` (synthetic words only)."""

from __future__ import annotations

import pytest

from cutpoint.styles import LAUGHTER
from cutpoint.transcribe import _is_repeat_loop, _norm_text, is_laugh, keyword_hits, laughter_hits


def _said(*pieces: str, step: float = 1.0) -> list[dict]:
    """Transcript words, one per second, as Whisper writes them (a leading space each)."""
    return [
        {"word": f" {p}", "start": i * step, "end": i * step + 0.5} for i, p in enumerate(pieces)
    ]


@pytest.mark.parametrize(
    "marker", ["[laughter]", "(laughs)", "*laughing*", "[LAUGHTER]", "(Laughing)", "[giggles]"]
)
def test_whisper_laughter_markers_are_laughter_hits(marker):
    (hit,) = laughter_hits(_said("so", marker, "anyway"))
    assert hit[0] == 1.0 and hit[1] == 1.0
    assert hit[2] == marker[1:-1].lower()


def test_a_marker_of_several_words_is_one_hit_at_its_first_word():
    (hit,) = laughter_hits(_said("ok", "[light", "laughter]", "right"))
    assert hit == (1.0, 1.0, "light laughter")


@pytest.mark.parametrize(
    "words",
    [
        ("he", "said", "laughter", "is", "funny"),
        ("stop", "laughing", "at", "me"),
        ("i", "laugh", "every", "time"),
        ("Laughter,", "he", "says."),
        ("the", "(laughing", "stock", "of", "town"),  # no closing mark
        ("what", "the", "f***", "are", "you", "laughing", "at", "s***"),  # censored profanity
        ("so", "(laughs]", "anyway"),  # mismatched delimiters
        ("so", "[laughs)", "anyway"),
    ],
)
def test_the_spoken_word_laugh_or_laughter_is_not_a_laughter_hit(words):
    assert laughter_hits(_said(*words)) == []


def test_each_laughter_word_counts_once():
    hits = laughter_hits(_said("haha", "hah", "hahaha", "hehe", "lmao", "lol"))
    assert [(t, p) for t, _, p in hits] == [
        (0.0, "haha"),
        (1.0, "hah"),
        (2.0, "haha"),
        (3.0, "hehe"),
        (4.0, "lmao"),
        (5.0, "lol"),
    ]
    assert [w for _, w, _ in hits] == [1.0, 0.8, 1.0, 0.8, 1.0, 0.8]  # the strongest match


def test_keyword_hits_count_every_match_unless_asked_for_one():
    assert len(keyword_hits(_said("haha"), LAUGHTER)) == 2
    assert len(keyword_hits(_said("haha"), LAUGHTER, once=True)) == 1


def test_laughing_interjections_still_count_beside_the_markers():
    hits = laughter_hits(_said("haha", "no", "[laughs]", "lol"))
    assert {(t, p) for t, _, p in hits} >= {(0.0, "haha"), (2.0, "laughs"), (3.0, "lol")}


@pytest.mark.parametrize("word", ["laugh", "laughing", " Laughs,"])
def test_the_plain_word_laugh_is_a_laugh_only_with_spoken_laugh(word):
    assert is_laugh(word)
    assert is_laugh(word, spoken_laugh=True)
    assert not is_laugh(word, spoken_laugh=False)
    assert laughter_hits(_said("so", word.strip(), "anyway")) == []


@pytest.mark.parametrize("marker", ["[laughter]", "(laughs)", "*laughing*", "[light laughter]"])
def test_the_laughter_markers_count_in_both_modes(marker):
    # is_laugh reads one word: its stem after the brackets are dropped ("[light" is none)
    assert all(is_laugh(w) == ("laugh" in w) for w in marker.split())
    (hit,) = laughter_hits(_said("so", *marker.split(), "anyway"))
    assert hit == (1.0, 1.0, marker[1:-1])


@pytest.mark.parametrize(
    ("word", "weight"),
    [("haha", 1.0), ("hahaha", 1.0), ("lol", 0.8), ("lmao", 1.0), ("dying", 0.6)],
)
def test_the_interjections_count_in_both_modes(word, weight):
    assert is_laugh(word) and is_laugh(word, spoken_laugh=False)
    assert laughter_hits(_said("ok", word)) == [
        (1.0, weight, word[:4] if word.startswith("haha") else word)
    ]


@pytest.mark.parametrize("word", ["blorp", "", "...", "[music]"])
def test_a_word_without_a_laughter_stem_counts_in_neither_mode(word):
    assert not is_laugh(word) and not is_laugh(word, spoken_laugh=False)
    assert laughter_hits(_said("ok", word)) == []


def test_marker_stems_count_only_inside_brackets_for_is_laugh_too():
    """``giggl``/``chuckl`` are marker stems of laughter_hits, no is_laugh stems."""
    assert laughter_hits(_said("[giggles]")) == [(0.0, 1.0, "giggles")]
    assert not is_laugh("giggles") and not is_laugh("[chuckles]")


def test_keywords_in_any_script_match_their_own_words_only():
    """#1095: a Cyrillic keyword was emptied by the ASCII rule and hit every word."""
    hits = keyword_hits(_said("привет", "Ура!", "мир"), {"ура": 1.0, "über*": 0.5})  # noqa: RUF001
    assert [(t, p) for t, _, p in hits] == [(1.0, "ура")]  # noqa: RUF001
    assert [p for _, _, p in keyword_hits(_said("Überall"), {"über*": 0.5})] == ["über"]
    assert [p for _, _, p in keyword_hits(_said("नमस्ते"), {"नमस्ते": 1.0})] == ["नमस्ते"]


@pytest.mark.parametrize("pattern", ["!!", "* *", "—"])
def test_a_keyword_with_no_letters_or_digits_never_matches(pattern):
    assert keyword_hits(_said("so", "!!", "—", "anyway"), {pattern: 1.0}) == []


def test_a_repeated_phrase_in_any_script_is_a_loop():
    assert _is_repeat_loop("раз два, раз два, раз два, раз два")
    assert not _is_repeat_loop("раз два три четыре пять шесть семь восемь")
    assert _norm_text("Ура, МИР!") == "ура  мир"  # noqa: RUF001
    assert _norm_text("Don't stop, now!") == "don't stop  now"  # ASCII as before


def test_keywords_in_unspaced_scripts_are_found_inside_words():
    """The owner's answer on #1095: Han, Kana, Thai, Lao, Khmer and Myanmar words are split into
    characters, as in HUD text; a keyword is a run of them, one hit per run."""
    hits = keyword_hits(_said("我", "击杀了", "他击杀击杀"), {"击杀": 1.0})
    assert [t for t, _, _ in hits] == [1.0, 2.0, 2.0]
    assert [p for _, _, p in keyword_hits(_said("击", "杀"), {"击杀": 1.0})] == ["击杀"]
    assert keyword_hits(_said("杀击"), {"击杀": 1.0}) == []
    assert [p for _, _, p in keyword_hits(_said("ฆ่าแล้ว"), {"ฆ่า": 1.0})] == ["ฆ่า"]
    assert [p for _, _, p in keyword_hits(_said("击杀了"), {"击*": 1.0})] == ["击"]


def test_one_word_counts_once_for_keywords_at_different_characters():
    hits = keyword_hits(_said("击杀了", "杀"), {"杀": 1.0, "击杀": 2.0}, once=True)
    assert [(t, w, p) for t, w, p in hits] == [(0.0, 2.0, "击杀"), (1.0, 1.0, "杀")]
    assert len(keyword_hits(_said("击杀了"), {"杀": 1.0, "击杀": 2.0})) == 2  # without once


def test_unspaced_laughter_is_no_repeat_loop():
    """_norm_text keeps an unspaced segment as one word: nine characters of laughter are no loop."""
    assert not _is_repeat_loop("哈哈哈哈哈哈哈哈哈")
    assert _is_repeat_loop("谢谢 谢谢 谢谢 谢谢 谢谢 谢谢 谢谢 谢谢 谢谢")
