import pandas as pd
import pytest

from src.data.loader import validate_dataset

COLUMNS = ["school", "age", "studytime", "failures", "absences", "G1", "G2", "G3"]


def test_empty_frame_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(pd.DataFrame(columns=COLUMNS), "math")


def test_missing_column_is_named_in_the_error():
    df = pd.DataFrame({c: [1] for c in COLUMNS if c != "G3"})
    with pytest.raises(ValueError, match="G3"):
        validate_dataset(df, "math")


def test_complete_frame_passes():
    df = pd.DataFrame({c: [1] for c in COLUMNS})
    assert validate_dataset(df, "math") is True
