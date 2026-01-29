"""Pytest fixtures and config."""
import sys
from pathlib import Path

import pytest

# project root (task 1)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_csv(tmp_path):
    """Minimal valid CSV for training (8 rows, 4 fit / 4 not_fit for stratified split)."""
    p = tmp_path / "resumes.csv"
    p.write_text(
        "resume_text,label\n"
        "Python developer. ML experience.,fit\n"
        "No experience. Need job.,not_fit\n"
        "Data scientist. Python pandas.,fit\n"
        "Accountant. Excel only.,not_fit\n"
        "Engineer. Python. 3 years.,fit\n"
        "Sales. No technical skills.,not_fit\n"
        "ML engineer. scikit-learn.,fit\n"
        "Driver. No coding.,not_fit\n"
    )
    return str(p)
