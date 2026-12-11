"""Tests for the deployment bootstrap that rebuilds missing data and models."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import ensure_artifacts as boot  # noqa: E402


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    model_dirs = [tmp_path / "regression", tmp_path / "classification"]
    for directory in model_dirs:
        directory.mkdir()
    monkeypatch.setattr(boot, "DATA_DIR", data_dir)
    monkeypatch.setattr(boot, "MODEL_DIRS", model_dirs)
    return data_dir, model_dirs


def _write_models(model_dirs):
    for directory in model_dirs:
        for subject in boot.SUBJECTS:
            for mode in boot.MODES:
                for suffix in boot.SUFFIXES:
                    (directory / f"{subject}_{mode}_{suffix}").write_text("x")


def test_data_is_missing_when_one_file_is_absent(workspace):
    data_dir, _ = workspace
    (data_dir / boot.DATA_FILES[0]).write_text("x")
    assert boot._data_missing() is True


def test_data_is_present_when_every_file_exists(workspace):
    data_dir, _ = workspace
    for name in boot.DATA_FILES:
        (data_dir / name).write_text("x")
    assert boot._data_missing() is False


def test_models_stay_missing_until_every_file_exists(workspace):
    _, model_dirs = workspace
    assert boot._models_missing() is True
    _write_models(model_dirs)
    assert boot._models_missing() is False


def test_ensure_artifacts_downloads_then_trains(workspace, monkeypatch):
    calls = []
    monkeypatch.setattr(boot, "_download_data", lambda: calls.append("download"))
    monkeypatch.setattr(boot, "_train_models", lambda: calls.append("train"))
    boot.ensure_artifacts()
    assert calls == ["download", "train"]


def test_ensure_artifacts_does_nothing_when_everything_exists(workspace, monkeypatch):
    data_dir, model_dirs = workspace
    for name in boot.DATA_FILES:
        (data_dir / name).write_text("x")
    _write_models(model_dirs)
    calls = []
    monkeypatch.setattr(boot, "_download_data", lambda: calls.append("download"))
    monkeypatch.setattr(boot, "_train_models", lambda: calls.append("train"))
    boot.ensure_artifacts()
    assert calls == []


def test_ensure_data_only_downloads(workspace, monkeypatch):
    calls = []
    monkeypatch.setattr(boot, "_download_data", lambda: calls.append("download"))
    boot.ensure_data()
    assert calls == ["download"]
