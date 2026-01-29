"""
Model training and evaluation for resume screening.
Supports multiple classifiers, k-fold CV, calibration, ROC/AUC. Saves artifacts to disk.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config as cfg_module
from .preprocessing import get_train_test_split, prepare_features, preprocess_dataframe

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_resumes.csv"


def _base_estimator(name: str, class_weight: str, random_state: int):
    """Return a base classifier (before calibration)."""
    cw = class_weight if class_weight in ("balanced", "balanced_subsample") else None
    if name == "logistic":
        return LogisticRegression(max_iter=2000, random_state=random_state, C=1.0, class_weight=cw)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, random_state=random_state, class_weight=cw)
    if name == "svm":
        return SVC(kernel="linear", probability=True, random_state=random_state, class_weight=cw)
    if name == "xgb":
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=random_state)
        except ImportError:
            logger.warning("xgboost not found; falling back to logistic")
            return LogisticRegression(max_iter=2000, random_state=random_state, C=1.0, class_weight=cw)
    return LogisticRegression(max_iter=2000, random_state=random_state, C=1.0, class_weight=cw)


def _roc_auc_and_curve(y_true: np.ndarray, y_prob: np.ndarray, classes: List[str], positive_class: str):
    """Compute ROC AUC and (fpr, tpr) for positive class. Binary or one-vs-rest."""
    n_classes = len(classes)
    try:
        pos_idx = list(classes).index(positive_class)
    except ValueError:
        pos_idx = 1 if n_classes == 2 else 0
    y_bin = (y_true == pos_idx).astype(int)
    y_score = y_prob[:, pos_idx] if y_prob.shape[1] > 1 else y_prob.ravel()
    auc = roc_auc_score(y_bin, y_score)
    fpr, tpr, _ = roc_curve(y_bin, y_score)
    return float(auc), fpr.tolist(), tpr.tolist()


def train_model(
    data_path: Optional[str] = None,
    model_dir: Optional[str] = None,
    random_state: Optional[int] = None,
    test_size: Optional[float] = None,
    cv_folds: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Load data, train classifier (with optional calibration), evaluate, save artifacts.
    Uses config for classifier, calibration, class_weight, CV, etc.
    """
    cfg_module.load_config()
    data_path = data_path or cfg_module.get("paths.data") or str(DEFAULT_DATA_PATH)
    model_dir = Path(model_dir or cfg_module.get("paths.models") or DEFAULT_MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    rs = random_state if random_state is not None else cfg_module.get("model.random_state", 42)
    ts = test_size if test_size is not None else cfg_module.get("model.test_size", 0.2)
    clf_name = cfg_module.get("model.classifier", "logistic")
    use_cal = cfg_module.get("model.use_calibration", True)
    class_weight = cfg_module.get("model.class_weight") or "balanced"
    k_cv = cv_folds if cv_folds is not None else cfg_module.get("model.cv_folds", 5)
    positive_class = cfg_module.get("ui.positive_class", "fit")

    train_df, test_df, vectorizer, label_encoder = get_train_test_split(data_path, test_size=ts, random_state=rs)
    X_train, y_train, _, _ = prepare_features(
        train_df, vectorizer=vectorizer, label_encoder=label_encoder, fit=False
    )
    X_test, y_test, _, _ = prepare_features(
        test_df, vectorizer=vectorizer, label_encoder=label_encoder, fit=False
    )

    base = _base_estimator(clf_name, class_weight, rs)
    if use_cal:
        n_unq = len(np.unique(y_train))
        cal_cv = min(max(2, n_unq), max(2, k_cv))
        model = CalibratedClassifierCV(base, cv=cal_cv, method="sigmoid")
    else:
        model = base
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    classes = label_encoder.classes_.tolist()

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=classes, output_dict=True, zero_division=0
        ),
        "classes": classes,
        "classifier": clf_name,
        "use_calibration": use_cal,
        "class_weight": class_weight,
    }

    try:
        auc, fpr, tpr = _roc_auc_and_curve(y_test, y_prob, classes, positive_class)
        metrics["roc_auc"] = auc
        metrics["roc_fpr"] = fpr
        metrics["roc_tpr"] = tpr
    except Exception as e:
        logger.warning("ROC/AUC computation failed: %s", e)
        metrics["roc_auc"] = None
        metrics["roc_fpr"] = []
        metrics["roc_tpr"] = []

    min_per_class = min(np.bincount(y_train))
    n_splits = min(k_cv, max(2, min_per_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
    cv_scores = cross_val_score(base, X_train, y_train, cv=skf, scoring="accuracy")
    metrics["cv_mean_accuracy"] = float(np.mean(cv_scores))
    metrics["cv_std_accuracy"] = float(np.std(cv_scores))
    metrics["cv_folds"] = n_splits

    joblib.dump(model, model_dir / "model.joblib")
    joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
    joblib.dump(label_encoder, model_dir / "label_encoder.joblib")
    with open(model_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Model saved to %s. Accuracy=%.4f CV=%.4f±%.4f", model_dir, metrics["accuracy"], metrics["cv_mean_accuracy"], metrics["cv_std_accuracy"])
    return {"metrics": metrics, "model_dir": str(model_dir)}


def evaluate_saved_model(
    model_dir: Optional[str] = None,
    data_path: Optional[str] = None,
    test_size: Optional[float] = None,
    random_state: Optional[int] = None,
) -> Dict[str, Any]:
    """Load saved model and evaluate on test split. Returns metrics."""
    cfg_module.load_config()
    model_dir = Path(model_dir or cfg_module.get("paths.models") or DEFAULT_MODEL_DIR)
    data_path = data_path or cfg_module.get("paths.data") or str(DEFAULT_DATA_PATH)
    if not (model_dir / "model.joblib").exists():
        raise FileNotFoundError(f"No saved model in {model_dir}. Run train_model first.")

    model = joblib.load(model_dir / "model.joblib")
    vectorizer = joblib.load(model_dir / "vectorizer.joblib")
    label_encoder = joblib.load(model_dir / "label_encoder.joblib")

    ts = test_size if test_size is not None else cfg_module.get("model.test_size", 0.2)
    rs = random_state if random_state is not None else cfg_module.get("model.random_state", 42)
    _, test_df, _, _ = get_train_test_split(data_path, test_size=ts, random_state=rs)
    test_df = preprocess_dataframe(test_df)
    X_test, y_test, _, _ = prepare_features(
        test_df, vectorizer=vectorizer, label_encoder=label_encoder, fit=False
    )
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    classes = label_encoder.classes_.tolist()
    positive_class = cfg_module.get("ui.positive_class", "fit")

    out = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classes": classes,
    }
    try:
        auc, fpr, tpr = _roc_auc_and_curve(y_test, y_prob, classes, positive_class)
        out["roc_auc"] = auc
        out["roc_fpr"] = fpr
        out["roc_tpr"] = tpr
    except Exception:
        out["roc_auc"] = None
        out["roc_fpr"] = []
        out["roc_tpr"] = []
    return out
