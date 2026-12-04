"""Predicted grades stay on the 0 to 20 scale."""
import pytest

from src.models.prediction import MAX_GRADE, MIN_GRADE, clip_grade


def test_grade_inside_the_scale_is_unchanged():
    assert clip_grade(13.4) == 13.4


def test_grade_above_the_scale_is_capped():
    assert clip_grade(21.7) == MAX_GRADE


def test_grade_below_the_scale_is_raised_to_zero():
    assert clip_grade(-0.8) == MIN_GRADE


@pytest.mark.parametrize("edge", [0, 20])
def test_edges_are_kept(edge):
    assert clip_grade(edge) == float(edge)


def test_result_is_a_float():
    assert isinstance(clip_grade(10), float)
