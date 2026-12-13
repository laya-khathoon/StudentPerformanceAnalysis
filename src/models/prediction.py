from pathlib import Path

import joblib
import pandas as pd

from src.analysis.class_stats import (
    EXCELLENT_GRADE,
    GOOD_GRADE,
    MAX_GRADE,
    MIN_GRADE,
    PASS_GRADE,
)
from src.features.feature_engineering import create_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_REGRESSION_MODEL_DIR = (
    PROJECT_ROOT / "models" / "school" / "regression"
)

DEFAULT_CLASSIFICATION_MODEL_DIR = (
    PROJECT_ROOT / "models" / "school" / "classification"
)

VALID_SUBJECTS = ["Mathematics", "Portuguese"]
VALID_MODES = ["early", "later"]

# The grade scale and the band lines live in src/analysis/class_stats.py, so
# the dashboard, the band helper and the class statistics cannot drift apart.


def clip_grade(grade):
    """Keep a predicted grade inside the real 0 to 20 grading scale.

    A regression model can predict a value slightly below 0 or above 20,
    which no student can actually score.
    """
    return min(max(float(grade), MIN_GRADE), MAX_GRADE)


def _validate_inputs(student_data, subject, mode):
    if subject not in VALID_SUBJECTS:
        raise ValueError(
            "Subject must be Mathematics or Portuguese."
        )

    if mode not in VALID_MODES:
        raise ValueError(
            "Prediction mode must be early or later."
        )

    if not isinstance(student_data, dict) or not student_data:
        raise ValueError(
            "Student data must be a non-empty dictionary."
        )


def _load_model_and_preprocessor(model_directory, subject, mode):
    model_path = (
        model_directory /
        f"{subject.lower()}_{mode}_best_model.joblib"
    )

    preprocessor_path = (
        model_directory /
        f"{subject.lower()}_{mode}_preprocessor.joblib"
    )

    if not model_path.exists() or not preprocessor_path.exists():
        # Fresh deployment (e.g. Streamlit Cloud): the repo does not
        # store the dataset or trained models, so build them once here.
        from src.models.ensure_artifacts import ensure_artifacts

        ensure_artifacts()

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    if not preprocessor_path.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {preprocessor_path}"
        )

    return joblib.load(model_path), joblib.load(preprocessor_path)


def _prepare_input(student_data, mode, preprocessor):
    input_df = pd.DataFrame([student_data])

    engineered_df = create_features(
        input_df,
        prediction_mode=mode
    )

    return preprocessor.transform(engineered_df)


def grade_band(grade):
    """Describe a 0 to 20 grade in plain words.

    Below 10 is "Fail" (the same line predict_at_risk uses), 10 to under 14
    is "Pass", 14 to under 17 is "Good" and 17 or more is "Excellent".
    """
    grade = float(grade)
    if not MIN_GRADE <= grade <= MAX_GRADE:
        raise ValueError("Grade must be between 0 and 20.")
    if grade < PASS_GRADE:
        return "Fail"
    if grade < GOOD_GRADE:
        return "Pass"
    if grade < EXCELLENT_GRADE:
        return "Good"
    return "Excellent"


def points_from_pass(grade):
    """Return how many points a 0 to 20 grade is above (+) or below (-) the pass mark.

    The pass mark is PASS_GRADE (10). A grade of 12.5 is +2.5; a grade of 7 is -3.
    """
    grade = float(grade)
    if not MIN_GRADE <= grade <= MAX_GRADE:
        raise ValueError("Grade must be between 0 and 20.")
    return round(grade - PASS_GRADE, 2)


LOW_RISK_BELOW = 0.33
HIGH_RISK_FROM = 0.66


def risk_band(probability):
    """Describe an at-risk probability in plain words.

    Below 33% is "Low", 33% up to 66% is "Medium" and 66% or more is "High".
    These are display bands only; predict_at_risk still returns the model's
    own 0 or 1 flag.
    """
    probability = float(probability)
    if not 0 <= probability <= 1:
        raise ValueError("Probability must be between 0 and 1.")
    if probability < LOW_RISK_BELOW:
        return "Low"
    if probability < HIGH_RISK_FROM:
        return "Medium"
    return "High"


def predict_final_grade(student_data, subject, mode, model_dir=None):
    """
    Predict a student's final grade using a saved regression model.

    Parameters:
        student_data: Dictionary containing student input features.
        subject: Mathematics or Portuguese.
        mode: early or later.
        model_dir: Optional directory containing saved models.

    Returns:
        Predicted final grade as a float, kept between 0 and 20.
    """

    _validate_inputs(student_data, subject, mode)

    model_directory = (
        Path(model_dir) if model_dir else DEFAULT_REGRESSION_MODEL_DIR
    )

    model, preprocessor = _load_model_and_preprocessor(
        model_directory, subject, mode
    )

    processed_input = _prepare_input(student_data, mode, preprocessor)

    prediction = clip_grade(model.predict(processed_input)[0])

    return prediction


def predict_at_risk(student_data, subject, mode, model_dir=None):
    """
    Predict whether a student is at risk of failing (final grade
    below 10) using a saved classification model.

    Parameters:
        student_data: Dictionary containing student input features.
        subject: Mathematics or Portuguese.
        mode: early or later.
        model_dir: Optional directory containing saved models.

    Returns:
        Tuple of (prediction, probability):
            prediction: 1 when the student is classified at risk,
                otherwise 0.
            probability: Model-estimated probability of being
                at risk, between 0 and 1.
    """

    _validate_inputs(student_data, subject, mode)

    model_directory = (
        Path(model_dir) if model_dir else DEFAULT_CLASSIFICATION_MODEL_DIR
    )

    model, preprocessor = _load_model_and_preprocessor(
        model_directory, subject, mode
    )

    processed_input = _prepare_input(student_data, mode, preprocessor)

    prediction = int(model.predict(processed_input)[0])
    probability = float(model.predict_proba(processed_input)[0, 1])

    return prediction, probability
