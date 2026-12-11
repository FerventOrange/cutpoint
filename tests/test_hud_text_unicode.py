"""HUD text in any script (#1085, A137): the normalisers keep non-Latin letters and digits,
and ASCII text gives exactly what it gave before (invented names and lines only)."""

from __future__ import annotations

import ast
import difflib
import random
import re
import string
from pathlib import Path

import numpy as np
import pytest

from cutpoint.events import discover, feed_parser, ocr_read, text, tracker
from cutpoint.events.discover import DiscoverParams, cluster_regions
from cutpoint.events.feed_parser import (
    FeedParser,
    _word_spans,
    fuzzy_contains,
    is_player,
    norm,
    similar,
)
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.ocr_read import Interpreter
from cutpoint.events.regions import Region
from cutpoint.events.tracker import EventTracker

TESTS = Path(__file__).parent


def _old_norm(t: str) -> str:
    """killfeed.norm before #1085 A137."""
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", t.upper())).strip()


def _old_norm_text(t: str) -> str:
    """discover._norm_text before #1085 A137."""
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _ascii_corpus() -> list[str]:
    """Every ASCII string literal of the event and discovery tests, and 5000 random ASCII
    strings (printable characters, control characters and runs of spaces)."""
    out: set[str] = set()
    for path in TESTS.glob("test_*.py"):
        if not re.search(r"discover|hud|killfeed|feed|ocr|event|announce|region|score", path.name):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.isascii()
            ):
                out.add(node.value)
    rng = random.Random(1085)
    chars = string.printable + "\x00\x07\x1b\x7f" + "  " * 10
    for _ in range(5000):
        out.add("".join(rng.choice(chars) for _ in range(rng.randint(0, 40))))
    return sorted(out)


ASCII = _ascii_corpus()


def test_ascii_text_normalises_as_before() -> None:
    assert len(ASCII) > 5000
    for t in ASCII:
        assert norm(t) == _old_norm(t), t
        assert text._alnum_words_any(t) == _old_norm(t), t  # the general rule agrees too
        assert discover._norm_text(t) == _old_norm_text(t), t
        assert _word_spans(norm(t), 6, 1) == _word_spans(_old_norm(t), 6, 1)


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("CAFÉ", "CAFÉ"),
        ("café", "CAFÉ"),  # one form for both cases
        ("Straße", "STRASSE"),
        ("".join(chr(ord(c) + 0xFEE0) for c in "Abc12"), "ABC12"),  # fullwidth
        ("x² ①", "X2 1"),  # superscript and circled digits
        ("Kip™", "KIP"),  # a symbol is no letter (NFKC would make it "TM")
        ("हिन्दी", "हिन्दी"),  # vowel signs stay
        ("ПОБЕДА!", "ПОБЕДА"),
        ("김철수 [x]", "김철수 X"),
        ("!!", ""),
        ("! ́ ?", ""),  # a mark with nothing before it is dropped
    ],
)
def test_text_in_any_script_keeps_its_letters(raw: str, want: str) -> None:
    assert norm(raw) == want


def test_the_audit_reproductions() -> None:
    assert fuzzy_contains("ПОБЕДА", "ПОБЕДА")
    assert fuzzy_contains("Игрок победа раунд", "ПОБЕДА")  # case aside
    assert fuzzy_contains("КОМАНДАПОБЕДИЛА", "КОМАНДА ПОБЕДИЛА")  # OCR dropped the space
    assert is_player("김철수", ("김철수",))
    assert not is_player("박영희", ("김철수",))


def test_two_empty_texts_are_no_match() -> None:
    assert similar("", "") == 0.0
    assert similar("--", "!!") == 0.0
    assert similar("Kip", "Kip") == 1.0
    assert similar("!́", "?́") == 0.0


NOTICE = Region("notice", 600, 700, 700, 100, "notice")
BOX = [[0, 0], [300, 0], [300, 60], [0, 60]]


def test_two_cyrillic_notices_are_two_events() -> None:
    interp = Interpreter(OcrParams(game="tilefall", fps=1.0), 1.0)
    interp.handle(5.0, NOTICE, None, [(BOX, "Игрок покинул игру", 0.9)])
    interp.handle(6.0, NOTICE, None, [(BOX, "Соединение потеряно", 0.9)])
    interp.handle(7.0, NOTICE, None, [(BOX, "Соединение потеряно", 0.9)])
    texts = [e["text"] for e in interp.tracker.events]
    assert texts == ["Игрок покинул игру", "Соединение потеряно"]


BLUE, ORANGE, BLACK, WHITE = (230, 140, 30), (30, 140, 240), (10, 10, 10), (255, 255, 255)


def _icon_line() -> np.ndarray:
    """A kill line crop (as tests/test_killfeed_icon_lines.py): blue name, icon, orange name."""
    img = np.zeros((30, 300, 3), np.uint8)
    img[:, :110] = BLUE
    img[:, 110:180] = BLACK
    img[10:20, 120:170] = WHITE
    img[:, 180:] = ORANGE
    for x in [*range(6, 104, 9), *range(186, 294, 9)]:
        img[8:22, x : x + 2] = WHITE
    return img


def test_korean_icon_kills_stay_two() -> None:
    parser = FeedParser({"row_notices": True}, (), 1.0)
    tracker = EventTracker(persist_s=3.0, fuzzy=0.8)
    img = _icon_line()
    for t, (a, b) in [(1.0, ("김철수", "박영희")), (1.3, ("이민호", "최지우"))]:
        items = [
            ([[0, 0], [110, 0], [110, 30], [0, 30]], a, 0.95),
            ([[180, 0], [300, 0], [300, 30], [180, 30]], b, 0.95),
        ]
        for ev in parser.parse(img, items):
            tracker.see(t, ev.pop("type"), ev.pop("key"), exclusive=True, **ev)
    evs = tracker.finish()
    assert sorted(e["text"] for e in evs) == ["김철수 > 박영희", "이민호 > 최지우"]


def test_a_non_latin_icon_feed_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """The icon feed of tests/test_discover_icon_feed.py with Cyrillic names: before, every
    name was "", so the region's text never changed and no name was seen."""
    import test_discover_icon_feed as icon_feed  # noqa: PLC0415

    names = ["Ольга", "Борис7", "Кирилл", "Нина", "Пётр", "Олег"]  # noqa: RUF001
    monkeypatch.setattr(icon_feed, "NAMES", names)
    proposals, _ = cluster_regions(icon_feed._frames(gap=70), DiscoverParams())
    feed = [p for p in proposals if icon_feed._at_feed(p)]
    assert [p["kind"] for p in feed] == ["feed"]
    assert feed[0]["evidence"]["icon_lines"] >= 0.9


# --------------------------------------------------------------------------- #1095


def _old_is_bound(t: str, i: int) -> bool:
    """feed_parser._is_bound before #1095."""
    if i <= 0 or i >= len(t):
        return True
    a, b = t[i - 1], t[i]
    if not (a.isalnum() and b.isalnum()):
        return True
    return (a.islower() and b.isupper()) or a.isdigit() != b.isdigit()


def test_ascii_text_splits_and_bounds_as_before() -> None:
    camel = re.compile(r"(?<=[a-z])(?=[A-Z])")
    for t in ASCII:
        assert text.camel_split(t) == camel.sub(" ", t), t
        assert text.split_unspaced(norm(t)) == norm(t), t
        assert text.letter_runs(t, 4) == re.findall(r"[^\W\d_]{4,}", t), t
        assert text.has_letter_run(t, 3) == bool(re.search(r"[^\W\d_]{3}", t)), t
        assert [t[a:b] for a, b, _ in text.alnum_tokens(t)] == re.findall(r"[^\W_]+", t), t
        assert text.strip_accents(t) == t
        assert all(feed_parser._is_bound(t, i) == _old_is_bound(t, i) for i in range(len(t) + 1))


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("KIP击杀ALDER", "KIP 击 杀 ALDER"),
        ("ひらがなカタカナ", "ひ ら が な カ タ カ ナ"),
        ("ฆ่าแล้ว", "ฆ่ า แ ล้ ว"),  # a Thai vowel or tone mark stays with its letter
        ("김철수 박영희", "김철수 박영희"),  # Hangul is written with spaces: unchanged
        ("CAFÉ", "CAFÉ"),
    ],
)
def test_each_letter_of_an_unspaced_script_is_a_word(raw: str, want: str) -> None:
    assert text.split_unspaced(norm(raw)) == want


def test_kill_words_and_phrases_are_found_in_unspaced_scripts() -> None:
    assert fuzzy_contains("玩家甲击杀玩家乙", "击杀")  # the audit's line
    assert fuzzy_contains("甲方击杀乙方", "击杀")
    assert fuzzy_contains("ผู้เล่นฆ่าศัตรู", "ฆ่า")
    assert fuzzy_contains("勝利しました", "勝利")
    assert not fuzzy_contains("玩家甲击败玩家乙", "击杀")
    parser = FeedParser({"kill_words": {"击杀": "kill"}}, (), 1.0)
    assert parser._word_split("玩家甲击杀玩家乙") == ("玩家甲", "玩家乙", "kill")
    assert parser._word_split("Kip击杀Alder") == ("Kip", "Alder", "kill")


@pytest.mark.parametrize(
    ("line", "phrase"),
    [
        ("甲乙丙", "丁乙丙"),  # one character of three is another
        ("丁乙戊", "丁乙丙"),
        ("KIP 丁乙 ALDER", "丁乙丙"),  # one dropped
        ("戊己庚辛", "壬己庚辛"),  # one of four
        ("ฆ่", "ฆ่า"),  # 2 letters (the tone mark does not count): exact
        ("甲击X杀乙", "击杀"),  # something between the two
    ],
)
def test_a_short_unspaced_phrase_must_match_exactly(line: str, phrase: str) -> None:
    """Review F1 of #1095: an unspaced phrase of 4 letters or fewer is matched exactly, as a Latin
    one of 4 characters or fewer is, not with the multi-word path's tolerance."""
    assert not fuzzy_contains(line, phrase)
    assert fuzzy_contains(f"X{phrase}Y", phrase)


def test_a_longer_unspaced_phrase_allows_a_dropped_character() -> None:
    assert fuzzy_contains("甲龙虎云会乙", "龙虎风云会")  # 5 letters, OCR dropped one
    assert not fuzzy_contains("甲龙虎乙", "龙虎风云会")


def test_a_mark_is_no_word_boundary() -> None:
    # "नमस्ते": a virama and a vowel sign inside the word; Thai "ฆ่า": a tone mark
    for t in ("नमस्ते", "ฆ่า", "Cafés"):
        marks = [i for i, c in enumerate(t) if text.is_mark(c)]
        assert marks and not any(feed_parser._is_bound(t, i) for i in marks), t
    assert not feed_parser._is_bound("नमस्ते", 4)  # after the virama, the letters decide
    assert feed_parser._is_bound("ฆ่า", 2)  # after the tone mark, the next Thai letter is a word
    parser = FeedParser({"kill_words": {"नम": "kill"}}, (), 1.0)
    assert parser._word_split("Kip नमस्ते Alder") is None  # no kill word inside the word


def test_letters_with_marks_make_runs_and_announcement_words() -> None:
    assert text.letter_runs("नमस्ते x", 4) == ["नमस्ते"]  # 4 letters with their marks
    assert text.has_letter_run("हिन्दी", 3)
    assert not text.has_letter_run("हि", 3)
    assert tracker._line_rest("हिन्दी WIN", "WIN") == "हिन्दी"  # a name beside the phrase
    assert tracker._announce_keys("नमस्ते") == ["नमस्ते"]
    assert tracker._announce_keys("हिन्द 4") == ["हिन्द #"]  # a shape keeps the marks
    assert tracker._announce_keys("हि 4") == []  # one letter beside digits
    e = {"text": "नमस्ते हिन्दी"}
    assert tracker._announce_screen(e, "नमस्ते", {"नमस्ते"}, set()) == "हिन्दी"


def test_a_short_tag_in_an_indic_script_is_a_whole_word() -> None:
    assert is_player("Kip हिंद", ("हिंद",))
    assert not is_player("Kip हिंदी", ("हिंद",))


def test_camel_case_splits_words_in_any_script() -> None:
    assert text.camel_split("ИгрокПобеда") == "Игрок Победа"
    assert text.camel_split("ÉcoleÉté") == "École Été"
    assert text.camel_split("CaféNoir") == "Café Noir"  # the accent stays
    assert fuzzy_contains("ИгрокПобеда", "ПОБЕДА")
    assert is_player("ПётрИва", ("Ива",))  # a short tag glued to a name


@pytest.mark.parametrize(
    ("raw", "last", "detail"),
    [
        ("TARGET DOWN by Kip", "DOWN", " by Kip"),
        (
            "".join(chr(ord(c) + 0xFEE0) for c in "TARGET DOWN").replace("\uff00", " ") + " by Kip",
            "DOWN",
            " by Kip",
        ),
        ("Café: Kip", "CAFÉ", ": Kip"),  # a decomposed accent ends the word
        ("Straße by Kip", "STRASSE", " by Kip"),  # case folding made it longer
        ("TargetDestroyed by Kip", "DESTROYED", " by Kip"),
        ("Target lost", "DOWN", None),
    ],
)
def test_a_banner_detail_is_found_where_nfkc_changed_the_text(raw, last, detail) -> None:
    end = ocr_read._phrase_end(raw, last)
    assert (raw[end:] if end >= 0 else None) == detail


def test_a_banner_keeps_its_detail_in_fullwidth_text() -> None:
    interp = Interpreter(OcrParams(game="tilefall", fps=1.0), 1.0)
    interp.phrases = ["TARGET DOWN"]
    wide = "".join(chr(ord(c) + 0xFEE0) if c.isalnum() else c for c in "TARGET DOWN")
    assert interp._phrases(5.0, NOTICE, f"{wide} by Kip", 0.9)
    (e,) = interp.tracker.events
    assert e["detail"] == "by Kip"


def test_an_accent_ocr_dropped_still_matches() -> None:
    assert similar("José", "Jose") == 1.0
    assert similar("JOSÉ", "jose") == 1.0
    assert similar("Kip", "Kap") == difflib.SequenceMatcher(None, "KIP", "KAP").ratio()
    assert similar("कि", "क") < 1.0  # an Indic vowel sign is a letter's sound, not an accent
    assert is_player("Jose", ("José",))
    assert is_player("José", ("Jose",))


@pytest.mark.parametrize(("line", "phrase"), [("ELIMINE", "ÉLIMINÉ"), ("ÉLIMINÉ", "ELIMINE")])
def test_a_banner_is_found_with_or_without_its_accents(line: str, phrase: str) -> None:
    """The owner's answer on #1095: kill words and banner phrases ignore Latin, Greek and
    Cyrillic accents, as :func:`similar` does."""
    assert fuzzy_contains(f"Kip {line}", phrase)
    assert fuzzy_contains(f"Kip {line}".replace("É", "É"), phrase)  # decomposed
    interp = Interpreter(OcrParams(game="tilefall", fps=1.0), 1.0)
    interp.phrases = [phrase]
    assert interp._phrases(5.0, NOTICE, f"{line} par Zoë", 0.9)
    (e,) = interp.tracker.events
    assert (e["detail"], e["raw"]) == ("par Zoë", f"{line} par Zoë")  # raw text as read


def test_a_kill_word_is_found_with_or_without_its_accents() -> None:
    parser = FeedParser({"kill_words": {"éliminé": "kill"}}, (), 1.0)
    assert parser._word_split("José ELIMINE Ñoño") == ("José", "Ñoño", "kill")  # names keep theirs
    assert parser._word_split("José eliminé Ñoño") == ("José", "Ñoño", "kill")
    parser = FeedParser({"kill_words": {"elimine": "kill"}}, (), 1.0)
    assert parser._word_split("Zoë éliminé Ana") == ("Zoë", "Ana", "kill")
    parser = FeedParser({"kill_words": {"tué": "kill"}}, (), 1.0)
    assert parser._word_split("Zoë TUE Ana") == ("Zoë", "Ana", "kill")
    assert parser._word_split("Zoë tuées Ana") is None  # a short word: still whole words


def test_indic_and_thai_marks_still_count_in_phrases() -> None:
    assert not fuzzy_contains("नमस x", "नमस्ते")
    assert not fuzzy_contains("ฆา", "ฆ่า")
    assert fuzzy_contains("ฆ่า", "ฆ่า")
