"""
Load saved model and run prediction on resume text.
Supports configurable threshold and input validation.
"""
import re
from pathlib import Path
from typing import Optional, Tuple, List

import joblib
import numpy as np

from . import config as cfg_module
from .preprocessing import clean_text

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def _validate_input(text: str) -> str:
    """Validate and sanitize input. Raises ValueError on invalid input."""
    if not isinstance(text, str):
        raise ValueError("Resume text cannot be empty")
    s = text.strip()
    if not s:
        raise ValueError("Resume text cannot be empty")
    max_chars = cfg_module.get("validation.max_resume_chars") or cfg_module.get("preprocessing.max_input_chars") or 100_000
    if len(s) > max_chars:
        raise ValueError(f"Resume text exceeds maximum length ({max_chars} characters)")
    disallow = cfg_module.get("validation.disallow_pattern") or ""
    if disallow and re.search(disallow, s):
        raise ValueError("Resume text contains disallowed pattern")
    return s


def load_artifacts(model_dir: Optional[str] = None) -> Tuple[any, any, any]:
    """Load model, vectorizer, label_encoder. Raises FileNotFoundError if missing."""
    cfg_module.load_config()
    root = Path(cfg_module.get("paths.models") or DEFAULT_MODEL_DIR)
    model_dir = Path(model_dir or root)
    for name in ("model.joblib", "vectorizer.joblib", "label_encoder.joblib"):
        if not (model_dir / name).exists():
            raise FileNotFoundError(f"Missing {name} in {model_dir}. Train the model first.")
    model = joblib.load(model_dir / "model.joblib")
    vectorizer = joblib.load(model_dir / "vectorizer.joblib")
    label_encoder = joblib.load(model_dir / "label_encoder.joblib")
    return model, vectorizer, label_encoder


def predict(
    resume_text: str,
    model_dir: Optional[str] = None,
    threshold: Optional[float] = None,
    positive_class: Optional[str] = None,
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """
    Predict label and confidence for a single resume.
    If threshold is set (and we have a binary positive_class), use P(positive) >= threshold
    to assign positive_class; otherwise use argmax.
    Returns (predicted_label, confidence, list of (class, prob)).
    """
    s = _validate_input(resume_text)
    text_clean = clean_text(s)
    if not text_clean:
        raise ValueError("Resume text is empty after cleaning")

    model, vectorizer, label_encoder = load_artifacts(model_dir)
    X = vectorizer.transform([text_clean])
    probs = model.predict_proba(X)[0]
    classes = label_encoder.classes_

    pos = positive_class or cfg_module.get("ui.positive_class", "fit")
    try:
        pos_idx = list(classes).index(pos)
    except ValueError:
        pos_idx = None

    if threshold is not None and pos_idx is not None and len(classes) == 2:
        p_pos = float(probs[pos_idx])
        if p_pos >= threshold:
            pred_label = str(classes[pos_idx])
            confidence = p_pos
        else:
            other_idx = 1 - pos_idx
            pred_label = str(classes[other_idx])
            confidence = float(probs[other_idx])
    else:
        pred_idx = int(np.argmax(probs))
        pred_label = str(classes[pred_idx])
        confidence = float(probs[pred_idx])

    prob_per_class = [(str(c), float(p)) for c, p in zip(classes, probs)]
    return pred_label, confidence, prob_per_class
