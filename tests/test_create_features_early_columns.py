import pandas as pd

from src.features.feature_engineering import create_features


def test_early_mode_drops_only_the_grade_columns():
    frame = pd.DataFrame({
        "Medu": [3], "Fedu": [3], "Dalc": [1], "Walc": [3],
        "G1": [10], "G2": [14], "absences": [2],
    })
    result = create_features(frame, "early")
    assert "G1" not in result.columns and "G2" not in result.columns
    assert "absences" in result.columns
    assert result.shape[0] == 1
