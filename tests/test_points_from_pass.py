"""Distance of a 0 to 20 grade from the pass mark."""
import pytest

from src.models.prediction import PASS_GRADE, points_from_pass


@pytest.mark.parametrize(
    "grade, expected",
    [(10, 0), (12.5, 2.5), (20, 10), (0, -10), (7, -3), (9.99, -0.01)],
)
def test_distance_from_the_pass_mark(grade, expected):
    assert points_from_pass(grade) == expected


def test_it_agrees_with_the_pass_line():
    assert points_from_pass(PASS_GRADE) == 0


@pytest.mark.parametrize("bad", [-0.1, 20.1])
def test_grade_off_the_scale_is_refused(bad):
    with pytest.raises(ValueError, match="between 0 and 20"):
        points_from_pass(bad)


def test_text_numbers_are_accepted():
    assert points_from_pass("11.5") == 1.5


def test_result_is_rounded_to_two_places():
    assert points_from_pass(10.123456) == 0.12
