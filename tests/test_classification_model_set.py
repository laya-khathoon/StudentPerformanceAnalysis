import pandas as pd
import pytest

from src.models.classification import get_classification_models


def test_expected_models_are_present():
    names = set(get_classification_models())
    assert {"Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"} <= names


def test_class_weight_follows_the_imbalance():
    y = pd.Series([0] * 8 + [1] * 2)
    model = get_classification_models(y)["XGBoost"]
    assert model.get_params()["scale_pos_weight"] == pytest.approx(4.0)


def test_weight_is_one_without_labels_or_positives():
    assert get_classification_models()["XGBoost"].get_params()["scale_pos_weight"] == 1.0
    y = pd.Series([0, 0, 0])
    assert get_classification_models(y)["XGBoost"].get_params()["scale_pos_weight"] == 1.0
