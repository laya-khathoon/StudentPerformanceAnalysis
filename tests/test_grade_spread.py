"""How wide a class is: range and sample standard deviation."""

import pytest

from src.analysis.class_stats import grade_spread


def test_range_is_highest_minus_lowest():
    assert grade_spread([8, 12, 20])["range"] == 12.0


def test_spread_of_identical_grades_is_zero():
    assert grade_spread([14, 14, 14]) == {"range": 0.0, "stdev": 0.0}


def test_one_grade_has_no_spread():
    assert grade_spread([16]) == {"range": 0.0, "stdev": 0.0}


def test_sample_deviation_matches_the_textbook_value():
    # Grades 2, 4, 4, 4, 5, 5, 7, 9: sample standard deviation is 2.138...
    assert grade_spread([2, 4, 4, 4, 5, 5, 7, 9])["stdev"] == 2.14


def test_a_wider_class_has_a_bigger_deviation():
    narrow = grade_spread([10, 11, 12])["stdev"]
    wide = grade_spread([2, 10, 19])["stdev"]
    assert wide > narrow


def test_grades_are_checked():
    with pytest.raises(ValueError):
        grade_spread([])
    with pytest.raises(ValueError):
        grade_spread([-1])
