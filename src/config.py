"""
Load and expose configuration from config.yaml.
"""
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

_CONFIG: Dict[str, Any] = {}
_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(p: str) -> Path:
    if p.startswith("/"):
        return Path(p)
    return _ROOT / p


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load config from YAML. Paths under paths.* are resolved relative to project root."""
    global _CONFIG
    path = config_path or _ROOT / "config.yaml"
    path = Path(path)
    if not path.exists():
        _CONFIG = _default_config()
        return _CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    paths = cfg.setdefault("paths", {})
    for k, v in (cfg.get("paths") or {}).items():
        if isinstance(v, str):
            paths[k] = str(_resolve_path(v))
    _CONFIG = cfg
    return _CONFIG


def _default_config() -> Dict[str, Any]:
    return {
        "paths": {
            "data": str(_ROOT / "data" / "sample_resumes.csv"),
            "models": str(_ROOT / "models"),
            "log_file": str(_ROOT / "logs" / "app.log"),
        },
        "model": {
            "classifier": "logistic",
            "use_calibration": True,
            "class_weight": "balanced",
            "cv_folds": 5,
            "test_size": 0.2,
            "random_state": 42,
        },
        "preprocessing": {"use_lemmatization": True, "max_input_chars": 100_000},
        "ui": {"default_threshold": 0.5, "positive_class": "fit", "history_max_entries": 100},
        "logging": {"level": "INFO"},
        "validation": {"max_resume_chars": 100_000},
    }


def get(key_path: str, default: Any = None) -> Any:
    """Get nested key, e.g. 'model.classifier'."""
    if not _CONFIG:
        load_config()
    keys = key_path.split(".")
    v = _CONFIG
    for k in keys:
        v = (v or {}).get(k)
        if v is None:
            return default
    return v
