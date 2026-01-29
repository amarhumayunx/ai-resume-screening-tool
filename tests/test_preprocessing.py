"""Tests for preprocessing."""
import pytest

from src.preprocessing import (
    load_resume_data,
    clean_text,
    preprocess_dataframe,
    prepare_features,
    get_train_test_split,
)


def test_clean_text_empty():
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_clean_text_basic():
    t = "  Hello   World!  "
    out = clean_text(t, use_lemmatization=False)
    assert "hello" in out
    assert "world" in out


def test_load_resume_data_not_found():
    with pytest.raises(FileNotFoundError):
        load_resume_data("/nonexistent/path.csv")


def test_load_resume_data_invalid_columns(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="resume_text|label"):
        load_resume_data(str(p))


def test_load_resume_data_ok(sample_csv):
    df = load_resume_data(sample_csv)
    assert "resume_text" in df.columns and "label" in df.columns
    assert len(df) == 8


def test_preprocess_dataframe(sample_csv):
    df = load_resume_data(sample_csv)
    out = preprocess_dataframe(df, use_lemmatization=False)
    assert len(out) <= 8
    assert out["resume_text"].str.len().gt(0).all()


def test_prepare_features(sample_csv):
    df = load_resume_data(sample_csv)
    df = preprocess_dataframe(df, use_lemmatization=False)
    X, y, vec, le = prepare_features(df, fit=True)
    assert X.shape[0] == len(df)
    assert len(le.classes_) >= 2


def test_get_train_test_split(sample_csv):
    train_df, test_df, vec, le = get_train_test_split(sample_csv, test_size=0.25, random_state=42)
    assert len(train_df) + len(test_df) == 8
    assert "resume_text" in train_df.columns
