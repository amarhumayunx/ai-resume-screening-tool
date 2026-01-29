# Task 1: Resume Screening Tool

AI-based resume screening using Python, Pandas, NumPy, and Scikit-learn.

## Setup

```bash
cd "task 1"
pip install -r requirements.txt
```

Optional: download NLTK data (used for lemmatization):

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

## Configuration

Edit `config.yaml` to change:

- **paths**: `data`, `models`, `log_file`
- **model**: `classifier` (logistic | rf | svm | xgb), `use_calibration`, `class_weight`, `cv_folds`, `test_size`, TF-IDF options
- **preprocessing**: `use_lemmatization`, `max_input_chars`
- **ui**: `default_threshold`, `positive_class`, `history_max_entries`
- **validation**: `max_resume_chars`, `disallow_pattern`
- **logging**: `level`

## Train model (first time)

The app can train from the sidebar. Or run programmatically:

```python
from src.train import train_model
train_model()  # uses config paths; override with data_path=..., model_dir=...
```

## Run app

```bash
streamlit run app.py
```

Or with Docker:

```bash
docker compose up --build
```

## Screens and features

1. **User input** – Paste text or upload **txt**, **csv**, or **PDF**.
2. **AI prediction** – Run prediction; **configurable threshold** (sidebar) for fit/not_fit.
3. **Result visualization** – Accuracy, precision, recall, F1, **AUC**, **CV metrics**, confusion matrix, **ROC curve**.

Additional:

- **Batch upload** – Multiple files; run predictions for all, **export CSV**.
- **Prediction history** – Recent predictions in an expander.

## Tests

```bash
cd "task 1"
pytest tests/ -v
```

## Project layout

- `config.yaml` – Configuration (paths, model, UI, validation, logging).
- `data/sample_resumes.csv` – Sample resumes and labels (fit/not_fit).
- `src/config.py` – Config loader.
- `src/preprocessing.py` – Text cleaning, lemmatization, TF-IDF, train/test split.
- `src/train.py` – Training (multi-classifier, CV, calibration, ROC/AUC).
- `src/predict.py` – Prediction with validation and optional threshold.
- `src/pdf_utils.py` – PDF text extraction.
- `src/logging_config.py` – Logging setup from config.
- `app.py` – Streamlit UI (single, batch, history, export).
- `tests/` – Pytest tests.
- `models/` – Saved model artifacts (after training).
- `logs/` – App log file (if configured).
