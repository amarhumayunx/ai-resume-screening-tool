"""
Configure logging from config (level, optional file handler).
"""
import logging
from pathlib import Path

from . import config as cfg_module


def setup_logging() -> None:
    """Set root logger level and add file handler if paths.log_file is set."""
    cfg_module.load_config()
    level = (cfg_module.get("logging.level") or "INFO").upper()
    logging.getLogger().setLevel(getattr(logging, level, logging.INFO))
    log_file = cfg_module.get("paths.log_file")
    if log_file:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(p, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logging.getLogger().addHandler(fh)
