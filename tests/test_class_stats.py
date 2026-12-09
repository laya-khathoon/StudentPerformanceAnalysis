"""Class-level grade statistics: percentile rank and the class summary."""
import pytest

from src.analysis.class_stats import class_summary, percentile_rank


def test_percentile_counts_grades_at_or_below():
    assert percentile_rank([10, 12, 14, 16], 12) == 50.0


def test_percentile_of_the_top_grade_is_a_hundred():
    assert percentile_rank([10, 12, 14, 16], 16) == 100.0


def test_ties_all_sit_at_a_hundred():
    assert percentile_rank([15, 15, 15], 15) == 100.0


def test_percentile_uses_the_whole_class():
    assert percentile_rank([10, 10, 10, 10], 10) == 100.0
    assert percentile_rank([10, 20, 20, 20], 10) == 25.0


def test_percentile_is_rounded_to_one_place():
    assert percentile_rank([10, 11, 12], 11) == 66.7


def test_grade_off_the_scale_is_refused():
    with pytest.raises(ValueError, match="between 0 and 20"):
        percentile_rank([10, 12], 21)


def test_words_are_refused():
    with pytest.raises(ValueError, match="must be a number"):
        percentile_rank(["ten"], 10)


def test_empty_class_is_refused():
    with pytest.raises(ValueError, match="at least one grade"):
        percentile_rank([], 10)


def test_summary_of_an_odd_class():
    assert class_summary([8, 12, 16]) == {
        "count": 3, "mean": 12.0, "median": 12.0,
        "highest": 16.0, "lowest": 8.0, "pass_rate": 66.7}


def test_summary_median_of_an_even_class_is_the_middle_two():
    assert class_summary([10, 12, 14, 16])["median"] == 13.0


def test_summary_counts_a_pass_at_exactly_ten():
    assert class_summary([10, 9])["pass_rate"] == 50.0


def test_summary_of_a_class_where_nobody_passes():
    assert class_summary([2, 4])["pass_rate"] == 0.0
