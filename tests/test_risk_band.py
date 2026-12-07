"""Plain-word bands for an at-risk probability."""
import pytest

from src.models.prediction import risk_band


@pytest.mark.parametrize(
    "probability, expected",
    [(0, "Low"), (0.32, "Low"), (0.33, "Medium"), (0.65, "Medium"),
     (0.66, "High"), (1, "High")],
)
def test_bands_and_their_edges(probability, expected):
    assert risk_band(probability) == expected


@pytest.mark.parametrize("bad", [-0.01, 1.01, 5])
def test_probability_off_the_scale_is_refused(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        risk_band(bad)


def test_text_numbers_are_accepted():
    assert risk_band("0.9") == "High"
