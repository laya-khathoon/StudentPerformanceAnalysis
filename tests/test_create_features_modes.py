import pandas as pd
import pytest

from src.features.feature_engineering import create_features


def _frame():
    return pd.DataFrame({
        "Medu": [3], "Fedu": [3], "Dalc": [1], "Walc": [3],
        "G1": [10], "G2": [14],
    })


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="early"):
        create_features(_frame(), "tomorrow")


def test_input_frame_is_not_modified():
    frame = _frame()
    before = list(frame.columns)
    create_features(frame, "later")
    assert list(frame.columns) == before


def test_default_mode_is_later():
    assert "total_grade" in create_features(_frame()).columns
