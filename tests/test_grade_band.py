"""Plain-word bands for a 0 to 20 grade."""
import pytest

from src.models.prediction import grade_band


@pytest.mark.parametrize(
    "grade, expected",
    [(0, "Fail"), (9.99, "Fail"), (10, "Pass"), (13.9, "Pass"),
     (14, "Good"), (16.99, "Good"), (17, "Excellent"), (20, "Excellent")],
)
def test_bands_and_their_edges(grade, expected):
    assert grade_band(grade) == expected


@pytest.mark.parametrize("bad", [-0.1, 20.1, 100])
def test_grade_off_the_scale_is_refused(bad):
    with pytest.raises(ValueError, match="between 0 and 20"):
        grade_band(bad)


def test_text_numbers_are_accepted():
    assert grade_band("15") == "Good"


def test_fail_line_matches_the_at_risk_line():
    from src.models.prediction import PASS_GRADE
    assert PASS_GRADE == 10
