import math

from src.models.evaluation import evaluate_classification, evaluate_regression


def test_perfect_ranking_gives_auc_one():
    metrics = evaluate_classification(
        [0, 0, 1, 1], [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
    )
    assert metrics["ROC-AUC"] == 1.0


def test_reversed_ranking_gives_auc_zero():
    metrics = evaluate_classification(
        [0, 0, 1, 1], [0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]
    )
    assert metrics["ROC-AUC"] == 0.0


def test_auc_uses_probabilities_not_labels():
    # Same correct labels, but worse ranking quality lowers ROC-AUC.
    good = evaluate_classification([0, 1], [0, 1], [0.1, 0.9])["ROC-AUC"]
    bad = evaluate_classification([0, 1], [0, 1], [0.6, 0.4])["ROC-AUC"]
    assert good > bad


def test_rmse_is_the_square_root_of_mse():
    metrics = evaluate_regression([10, 12, 14], [9, 12, 16])
    assert math.isclose(metrics["RMSE"], math.sqrt(metrics["MSE"]))
