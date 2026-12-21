"""students_needed_for_target: the count, the cap and the refusals."""
import pytest

from src.analysis.class_stats import students_needed_for_target

CLASS = [6, 8, 12, 13, 14, 15, 9, 11, 7, 16]


def test_a_target_above_the_current_rate_counts_the_extra_passes():
    assert students_needed_for_target(CLASS, 80) == {
        "pass_rate": 60.0, "target": 80.0,
        "passes_needed": 8, "students_needed": 2,
    }


def test_every_student_passing_is_eight_passes_over_ten():
    assert students_needed_for_target(CLASS, 100) == {
        "pass_rate": 60.0, "target": 100.0,
        "passes_needed": 10, "students_needed": 4,
    }


def test_a_target_already_met_needs_nobody():
    assert students_needed_for_target(CLASS, 50)["students_needed"] == 0


def test_a_class_already_at_full_marks_needs_nobody():
    assert students_needed_for_target([12, 13, 14], 100)["students_needed"] == 0


def test_the_total_never_exceeds_the_class():
    assert students_needed_for_target(CLASS, 100)["passes_needed"] == len(CLASS)


def test_a_rounding_edge_still_asks_for_the_higher_count():
    # 1 of 3 is 33.3%, and 50% of 3 rounds up to 2 passes, not 1.5.
    assert students_needed_for_target([12, 5, 6], 50)["passes_needed"] == 2


def test_an_empty_class_is_refused():
    with pytest.raises(ValueError, match="at least one grade"):
        students_needed_for_target([], 80)


def test_a_target_outside_the_percentage_range_is_refused():
    for bad in (-1, 101, 1000):
        with pytest.raises(ValueError, match="between 0 and 100"):
            students_needed_for_target(CLASS, bad)


def test_a_target_that_is_not_a_number_is_refused():
    with pytest.raises(ValueError, match="must be a number"):
        students_needed_for_target(CLASS, "eighty")


def test_the_pass_rate_matches_pass_rate():
    from src.analysis.class_stats import pass_rate
    assert students_needed_for_target(CLASS, 80)["pass_rate"] == pass_rate(CLASS)
