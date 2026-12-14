"""The at-risk list: grades below the pass line, lowest first."""

import pytest

from src.analysis.class_stats import PASS_GRADE, at_risk_grades


def test_grades_below_the_pass_mark_come_back_lowest_first():
    assert at_risk_grades([12, 4, 8, 15]) == [4, 8]


def test_a_grade_on_the_pass_line_is_not_at_risk():
    assert at_risk_grades([PASS_GRADE, 9.5]) == [9.5]


def test_a_class_where_everyone_passes_gives_an_empty_list():
    assert at_risk_grades([11, 14, 18]) == []


def test_a_different_pass_mark_can_be_used():
    assert at_risk_grades([10, 12, 14], pass_mark=13) == [10, 12]


def test_grades_are_checked():
    with pytest.raises(ValueError):
        at_risk_grades([21])
    with pytest.raises(ValueError):
        at_risk_grades([])
    with pytest.raises(ValueError):
        at_risk_grades([10], pass_mark="pass")
