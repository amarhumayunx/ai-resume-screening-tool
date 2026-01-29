"""Tests for predict module."""
import pytest

from src.predict import _validate_input, load_artifacts, predict
from src.train import train_model


def test_validate_input_empty():
    with pytest.raises(ValueError, match="empty"):
        _validate_input("")
    with pytest.raises(ValueError, match="empty"):
        _validate_input("   ")


def test_validate_input_too_long():
    with pytest.raises(ValueError, match="exceeds|maximum"):
        _validate_input("x" * 200_000)


def test_validate_input_ok():
    assert _validate_input("Hello world") == "Hello world"


def test_load_artifacts_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_artifacts(str(tmp_path))


def test_predict_requires_trained_model(sample_csv, tmp_path):
    train_model(data_path=sample_csv, model_dir=str(tmp_path), random_state=42, test_size=0.25, cv_folds=2)
    pred_label, conf, probs = predict("Python developer. ML.", model_dir=str(tmp_path))
    assert pred_label in ("fit", "not_fit")
    assert 0 <= conf <= 1
    assert len(probs) >= 2
