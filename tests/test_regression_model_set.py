from src.models.regression import get_regression_models


def test_expected_models_are_present():
    names = set(get_regression_models())
    assert {"Linear Regression", "Decision Tree", "Random Forest", "XGBoost"} <= names


def test_tree_models_use_a_fixed_seed():
    models = get_regression_models()
    assert models["Decision Tree"].get_params()["random_state"] == 42
    assert models["Random Forest"].get_params()["random_state"] == 42


def test_each_call_gives_fresh_models():
    first = get_regression_models()
    second = get_regression_models()
    assert first["Random Forest"] is not second["Random Forest"]
