"""Bands of one text style (:mod:`cutpoint.events.styles`), shared by HUD discovery and the
read's chat bands (#1532)."""

from __future__ import annotations

from cutpoint.events.styles import STYLE_JUMP, differs, kept_rows, row_size, style_bands


def test_rows_of_one_height_are_one_band_and_a_height_jump_cuts() -> None:
    keep = [1, 2, 3, 4]
    same = dict.fromkeys(keep, 20.0)
    assert style_bands(keep, same) == [[1, 2, 3, 4]]
    jump = {1: 20.0, 2: 20.0, 3: 20.0 * (1 + STYLE_JUMP) + 1, 4: 24.0 + 1}
    assert style_bands(keep, jump) == [[1, 2], [3, 4]]


def test_a_lone_row_of_another_height_is_noise() -> None:
    keep = [1, 2, 3, 4, 5]
    height = {1: 20.0, 2: 20.0, 3: 30.0, 4: 20.0, 5: 20.0}
    assert style_bands(keep, height) == [[1, 2, 3, 4, 5]]


def test_a_last_band_shorter_than_min_rows_joins_the_one_before() -> None:
    keep = [1, 2, 3, 4, 5]
    height = {1: 20.0, 2: 20.0, 3: 30.0, 4: 30.0, 5: 20.0}
    assert style_bands(keep, height, open_end=True) == [[1, 2], [3, 4, 5]]


def test_two_bands_with_a_short_last_one_become_one() -> None:
    keep = [1, 2, 3]
    height = {1: 20.0, 2: 20.0, 3: 30.0}
    assert style_bands(keep, height, open_end=True) == [[1, 2, 3]]


def test_rate_cuts_where_it_crosses_the_cut_on_both_sides() -> None:
    keep = [1, 2, 3, 4]
    height = dict.fromkeys(keep, 20.0)
    rate = {1: 9000.0, 2: 9000.0, 3: 20.0, 4: 20.0}
    assert style_bands(keep, height, min_rows=1, rate=rate, rate_cut=6000.0) == [[1, 2], [3, 4]]
    assert style_bands(keep, height) == [[1, 2, 3, 4]]  # no rate: one style


def test_open_end_lets_a_last_row_alone_be_a_band() -> None:
    keep = [1, 2, 3]
    height = dict.fromkeys(keep, 20.0)
    rate = {1: 9000.0, 2: 9000.0, 3: 20.0}
    args = {"min_rows": 1, "rate": rate, "rate_cut": 6000.0}
    assert style_bands(keep, height, **args, open_end=True) == [[1, 2], [3]]
    assert style_bands(keep, height, **args) == [[1, 2, 3]]  # its next row is missing


def test_default_cut_matches_discoverys_text_height_cut() -> None:
    # two rows of small chat text over two rows of a taller log: two bands, as discovery cuts
    keep = [3, 4, 20, 21]
    height = {3: 20.0, 4: 20.0, 20: 26.0, 21: 26.0}
    assert style_bands(keep, height) == [[3, 4], [20, 21]]


def test_differs_row_size_and_kept_rows() -> None:
    assert differs(20, 24) and not differs(20, 22)
    assert row_size(12, 1.0, [30.0] * 4) == 12  # a full-size picture keeps the step
    assert row_size(3.8, 0.32, [8.0, 8.0, 40.0, 40.0]) >= 8.0 * 0.99
    # noise rows: under 3 boxes or under a tenth of the busiest row's
    assert kept_rows({1: 100, 2: 5, 3: 10, 4: 2}) == [1, 3]
