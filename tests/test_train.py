"""Tests for train module."""
import json
from pathlib import Path

import pytest

from src.train import train_model, evaluate_saved_model


def test_train_model(sample_csv, tmp_path):
    out = train_model(data_path=sample_csv, model_dir=str(tmp_path), random_state=42, test_size=0.25, cv_folds=2)
    assert "metrics" in out and "model_dir" in out
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "vectorizer.joblib").exists()
    assert (tmp_path / "metrics.json").exists()
    m = out["metrics"]
    assert "accuracy" in m
    assert "confusion_matrix" in m
    assert "cv_mean_accuracy" in m


def test_evaluate_saved_model(sample_csv, tmp_path):
    train_model(data_path=sample_csv, model_dir=str(tmp_path), random_state=42, test_size=0.25, cv_folds=2)
    ev = evaluate_saved_model(model_dir=str(tmp_path), data_path=sample_csv, test_size=0.25, random_state=42)
    assert "accuracy" in ev
    assert "confusion_matrix" in ev
