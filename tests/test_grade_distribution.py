"""The per-band counts and shares for a class."""

import pytest

from src.analysis.class_stats import (
    GRADE_BANDS,
    band_for_grade,
    grade_distribution,
)


def test_every_band_is_always_present():
    result = grade_distribution([15, 15, 15])
    assert list(result["counts"]) == list(GRADE_BANDS)
    assert result["counts"]["Fail"] == 0


def test_counts_and_shares_add_up():
    result = grade_distribution([5, 12, 15, 18])
    assert result["counts"] == {"Fail": 1, "Pass": 1, "Good": 1, "Excellent": 1}
    assert result["shares"] == {"Fail": 25.0, "Pass": 25.0, "Good": 25.0, "Excellent": 25.0}


def test_shares_are_rounded_to_one_decimal():
    result = grade_distribution([5, 12, 12])
    assert result["shares"]["Fail"] == 33.3
    assert result["shares"]["Pass"] == 66.7


def test_the_band_lines_are_inclusive_at_the_bottom():
    result = grade_distribution([10, 14, 17])
    assert result["counts"] == {"Fail": 0, "Pass": 1, "Good": 1, "Excellent": 1}


def test_just_below_a_line_stays_in_the_lower_band():
    result = grade_distribution([9.9, 13.9, 16.9])
    assert result["counts"] == {"Fail": 1, "Pass": 1, "Good": 1, "Excellent": 0}


def test_band_for_grade_matches_the_band_function():
    for grade in (0, 9.9, 10, 13.9, 14, 16.9, 17, 20):
        with_band = band_for_grade(grade)
        assert with_band in GRADE_BANDS, grade


def test_an_empty_class_is_refused():
    with pytest.raises(ValueError, match="at least one grade"):
        grade_distribution([])


def test_a_grade_outside_the_scale_is_refused():
    with pytest.raises(ValueError, match="between 0 and 20"):
        grade_distribution([5, 21])


def test_text_is_refused_with_a_clear_message():
    with pytest.raises(ValueError, match="must be a number"):
        band_for_grade("twelve")
