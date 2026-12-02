import pandas as pd
import pytest

from src.data import loader


@pytest.fixture
def one_csv(tmp_path):
    frame = pd.DataFrame({"school": ["GP"], "age": [15], "studytime": [2],
                          "failures": [0], "absences": [2],
                          "G1": [10], "G2": [12], "G3": [14]})
    return tmp_path, frame


def test_missing_math_file_is_named(one_csv, monkeypatch):
    tmp_path, frame = one_csv
    frame.to_csv(tmp_path / "student-por.csv", sep=";", index=False)
    monkeypatch.setattr(loader, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="student-mat"):
        loader.load_school_datasets()


def test_missing_portuguese_file_is_named(one_csv, monkeypatch):
    tmp_path, frame = one_csv
    frame.to_csv(tmp_path / "student-mat.csv", sep=";", index=False)
    monkeypatch.setattr(loader, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="student-por"):
        loader.load_school_datasets()


def test_both_missing_reports_the_math_file_first(one_csv, monkeypatch):
    tmp_path, _ = one_csv
    monkeypatch.setattr(loader, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="student-mat"):
        loader.load_school_datasets()
