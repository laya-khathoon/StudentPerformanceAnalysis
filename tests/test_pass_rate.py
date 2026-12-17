"""The share of a class at or above the pass mark."""
import pytest

from src.analysis.class_stats import PASS_GRADE, pass_rate


def test_half_the_class_passes():
    assert pass_rate([8, 9, 12, 15]) == 50.0


def test_everyone_passing_is_a_hundred():
    assert pass_rate([10, 14, 19]) == 100.0


def test_nobody_passing_is_zero():
    assert pass_rate([2, 5, 9.9]) == 0.0


def test_a_grade_exactly_on_the_line_counts_as_a_pass():
    assert pass_rate([PASS_GRADE]) == 100.0


def test_a_custom_pass_mark_is_used():
    assert pass_rate([11, 13, 16], pass_mark=14) == 33.3


def test_the_share_is_rounded_to_one_decimal():
    assert pass_rate([12, 8, 8]) == 33.3


def test_a_single_grade_is_a_whole_class():
    assert pass_rate([17]) == 100.0


def test_no_grades_is_refused():
    with pytest.raises(ValueError):
        pass_rate([])


def test_a_grade_outside_the_scale_is_refused():
    with pytest.raises(ValueError):
        pass_rate([12, 25])


def test_a_pass_mark_outside_the_scale_is_refused():
    with pytest.raises(ValueError):
        pass_rate([12], pass_mark=21)
