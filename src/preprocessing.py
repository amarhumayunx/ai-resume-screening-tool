"""
Data preprocessing for resume screening.
Handles text cleaning, lemmatization, vectorization, and train/test splitting.
"""
import re
import logging
from pathlib import Path
from typing import Tuple, Optional, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from . import config as cfg_module

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_LEMMATIZER = None


def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is not None:
        return _LEMMATIZER
    try:
        import nltk
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
        from nltk.stem import WordNetLemmatizer
        from nltk.tokenize import word_tokenize
        _LEMMATIZER = (WordNetLemmatizer(), word_tokenize)
    except ImportError as e:
        logger.warning("nltk not available; lemmatization disabled: %s", e)
        _LEMMATIZER = False
    return _LEMMATIZER


def load_resume_data(csv_path: str) -> pd.DataFrame:
    """Load resume dataset from CSV. Raises FileNotFoundError if path invalid."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")
    df = pd.read_csv(path)
    if "resume_text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must have columns: resume_text, label")
    df = df.dropna(subset=["resume_text", "label"])
    logger.info("Loaded %d resumes from %s", len(df), csv_path)
    return df


def clean_text(text: str, use_lemmatization: Optional[bool] = None) -> str:
    """Normalize and clean resume text; optionally lemmatize."""
    if use_lemmatization is None:
        use_lemmatization = cfg_module.get("preprocessing.use_lemmatization", True)
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,;:!?\-]", "", text)
    text = text.strip()
    if use_lemmatization and text:
        lem = _get_lemmatizer()
        if lem and lem is not False:
            wnl, tokenize = lem
            try:
                tokens = tokenize(text)
                text = " ".join(wnl.lemmatize(t) for t in tokens)
            except Exception as e:
                logger.debug("Lemmatization failed: %s", e)
    return text


def preprocess_dataframe(df: pd.DataFrame, use_lemmatization: Optional[bool] = None) -> pd.DataFrame:
    """Clean resume_text column and return df."""
    use_lem = use_lemmatization if use_lemmatization is not None else cfg_module.get("preprocessing.use_lemmatization", True)
    df = df.copy()
    df["resume_text"] = df["resume_text"].astype(str).apply(lambda t: clean_text(t, use_lem))
    empty = df["resume_text"].str.len() == 0
    if empty.any():
        df = df.loc[~empty]
        logger.warning("Dropped %d rows with empty text after cleaning", int(empty.sum()))
    return df


def _tfidf_params() -> dict:
    m = cfg_module.get("model.tfidf") or {}
    return {
        "max_features": m.get("max_features", 5000),
        "min_df": m.get("min_df", 1),
        "max_df": m.get("max_df", 0.95),
        "ngram_range": tuple(m.get("ngram_range", [1, 2])),
        "stop_words": m.get("stop_words", "english"),
    }


def prepare_features(
    df: pd.DataFrame,
    vectorizer: Optional[TfidfVectorizer] = None,
    label_encoder: Optional[LabelEncoder] = None,
    fit: bool = True,
) -> Tuple[np.ndarray, np.ndarray, TfidfVectorizer, LabelEncoder]:
    """
    Prepare X (TF-IDF) and y (encoded labels). Optionally fit or reuse vectorizer/encoder.
    Returns X, y, vectorizer, label_encoder.
    """
    texts = df["resume_text"].values
    labels = df["label"].values

    if vectorizer is None:
        vectorizer = TfidfVectorizer(**_tfidf_params())
    if label_encoder is None:
        label_encoder = LabelEncoder()

    if fit:
        X = vectorizer.fit_transform(texts)
        y = label_encoder.fit_transform(labels)
    else:
        X = vectorizer.transform(texts)
        y = label_encoder.transform(labels)

    return X, y, vectorizer, label_encoder


def get_train_test_split(
    csv_path: str,
    test_size: Optional[float] = None,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, TfidfVectorizer, LabelEncoder]:
    """
    Load data, preprocess, split train/test, fit vectorizer and encoder on train.
    Returns train_df, test_df, vectorizer (fitted on train), label_encoder.
    """
    cfg_module.load_config()
    test_size = test_size if test_size is not None else cfg_module.get("model.test_size", 0.2)
    random_state = random_state if random_state is not None else cfg_module.get("model.random_state", 42)

    df = load_resume_data(csv_path)
    df = preprocess_dataframe(df)
    if len(df) < 5:
        raise ValueError("Need at least 5 samples after preprocessing")

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["label"]
    )
    _, _, vectorizer, label_encoder = prepare_features(train_df, fit=True)
    return train_df, test_df, vectorizer, label_encoder
