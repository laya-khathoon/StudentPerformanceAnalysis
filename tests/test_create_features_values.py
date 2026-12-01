import pandas as pd

from src.features.feature_engineering import create_features


def _frame():
    return pd.DataFrame({
        "Medu": [4, 1], "Fedu": [2, 1], "Dalc": [1, 5], "Walc": [3, 5],
        "G1": [10, 8], "G2": [12, 7],
    })


def test_parent_education_is_the_average():
    assert list(create_features(_frame())["parent_education_avg"]) == [3.0, 1.0]


def test_total_alcohol_adds_weekday_and_weekend():
    assert list(create_features(_frame())["total_alcohol"]) == [4, 10]


def test_grade_progress_can_be_negative():
    assert list(create_features(_frame())["grade_progress"]) == [2, -1]
