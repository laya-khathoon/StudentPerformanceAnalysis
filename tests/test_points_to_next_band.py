"""points_to_next_band: the gap to the band above, and the top band."""
import pytest

from src.analysis.class_stats import points_to_next_band


def test_a_fail_grade_needs_the_rest_of_the_pass_mark():
    assert points_to_next_band(6) == {
        "band": "Fail", "next_band": "Pass", "points_needed": 4.0}


def test_a_pass_grade_is_measured_to_good():
    assert points_to_next_band(12.4) == {
        "band": "Pass", "next_band": "Good", "points_needed": 1.6}


def test_a_good_grade_is_measured_to_excellent():
    assert points_to_next_band(14) == {
        "band": "Good", "next_band": "Excellent", "points_needed": 3.0}


def test_excellent_has_no_band_above_it():
    assert points_to_next_band(18.5) == {
        "band": "Excellent", "next_band": None, "points_needed": 0.0}


def test_the_band_lines_are_inclusive_as_elsewhere():
    assert points_to_next_band(10)["band"] == "Pass"
    assert points_to_next_band(10)["points_needed"] == 4.0
    assert points_to_next_band(17)["band"] == "Excellent"


def test_the_gap_is_rounded_to_one_place():
    assert points_to_next_band(16.86)["points_needed"] == 0.1


def test_a_grade_off_the_scale_is_refused():
    with pytest.raises(ValueError, match="between 0 and 20"):
        points_to_next_band(21)


def test_words_are_refused():
    with pytest.raises(ValueError, match="must be a number"):
        points_to_next_band("twelve")
