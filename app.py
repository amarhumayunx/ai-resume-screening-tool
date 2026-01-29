"""
Resume Screening Tool - Streamlit app.
Screens: User input, AI prediction, result visualization.
Improvements: config, PDF, batch upload, export, history, threshold, ROC/AUC.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config as cfg_module
from src.predict import predict as run_predict, load_artifacts
from src.train import train_model, DEFAULT_MODEL_DIR, DEFAULT_DATA_PATH

cfg_module.load_config()
from src.logging_config import setup_logging
setup_logging()
MODEL_DIR = Path(cfg_module.get("paths.models") or DEFAULT_MODEL_DIR)
DATA_PATH = Path(cfg_module.get("paths.data") or DEFAULT_DATA_PATH)


def _extract_text(uploaded) -> str:
    """Extract text from uploaded file (txt, csv, or pdf)."""
    raw = uploaded.read()
    name = (uploaded.name or "").lower()
    if name.endswith(".pdf"):
        from src.pdf_utils import extract_text_from_pdf
        return extract_text_from_pdf(raw)
    s = raw.decode("utf-8", errors="replace")
    if name.endswith(".csv"):
        try:
            df = pd.read_csv(pd.io.common.StringIO(s))
            col = "resume_text" if "resume_text" in df.columns else df.columns[0]
            return df[col].astype(str).str.cat(sep="\n")
        except Exception:
            return s
    return s


def _add_history(source: str, label: str, confidence: float, snippet: str = ""):
    max_entries = cfg_module.get("ui.history_max_entries") or 100
    hist = st.session_state.get("prediction_history") or []
    hist.insert(0, {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "label": label,
        "confidence": f"{confidence:.2%}",
        "snippet": (snippet or "")[:200],
    })
    st.session_state["prediction_history"] = hist[:max_entries]


def main():
    st.set_page_config(page_title="Resume Screening Tool", page_icon="📄", layout="wide")
    st.title("📄 Resume Screening Tool")
    st.markdown("AI-based resume screening: paste or upload resumes (txt, csv, pdf). Batch upload, export, and history supported.")

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    # Sidebar: config, train, threshold
    with st.sidebar:
        st.header("Model")
        if not (MODEL_DIR / "model.joblib").exists():
            st.warning("No model found. Train first.")
            if st.button("Train model (sample data)"):
                try:
                    with st.spinner("Training..."):
                        train_model(str(DATA_PATH), str(MODEL_DIR))
                    st.success("Model trained.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
        else:
            st.success("Model loaded.")
            if st.button("Retrain model"):
                try:
                    with st.spinner("Training..."):
                        train_model(str(DATA_PATH), str(MODEL_DIR))
                    st.success("Done.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        default_thresh = float(cfg_module.get("ui.default_threshold") or 0.5)
        threshold = st.slider("Decision threshold (P(fit))", 0.0, 1.0, default_thresh, 0.05)
        st.caption("Only used for binary fit/not_fit. Higher = stricter 'fit'.")

    mode = st.radio("Mode", ["Single resume", "Batch upload"], horizontal=True)

    # ---------- Single ----------
    if mode == "Single resume":
        st.header("1. User input")
        input_mode = st.radio("Input", ["Paste text", "Upload file"], horizontal=True, key="single_input")
        resume_text = ""
        if input_mode == "Paste text":
            resume_text = st.text_area("Paste resume text", height=200, placeholder="Paste resume content here...", key="paste")
        else:
            up = st.file_uploader("Upload (txt, csv, pdf)", type=["txt", "csv", "pdf"], key="single_upload")
            if up:
                try:
                    text = _extract_text(up)
                    resume_text = st.text_area("Extracted text (editable)", value=text, height=200, key="extracted")
                except Exception as e:
                    st.error(f"Could not extract text: {e}")

        st.header("2. AI prediction")
        if st.button("Run prediction", type="primary", key="run_single"):
            if not resume_text.strip():
                st.warning("Enter or upload resume text first.")
            elif not (MODEL_DIR / "model.joblib").exists():
                st.error("Train the model from the sidebar first.")
            else:
                try:
                    pred_label, confidence, prob_per_class = run_predict(
                        resume_text.strip(), str(MODEL_DIR), threshold=threshold
                    )
                    st.session_state["pred_label"] = pred_label
                    st.session_state["confidence"] = confidence
                    st.session_state["prob_per_class"] = prob_per_class
                    _add_history("Pasted" if input_mode == "Paste text" else "Upload", pred_label, confidence, resume_text[:200])
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        if "pred_label" in st.session_state and mode == "Single resume":
            st.metric("Prediction", st.session_state["pred_label"])
            st.metric("Confidence", f"{st.session_state['confidence']:.2%}")
            probs = st.session_state.get("prob_per_class", [])
            st.dataframe(pd.DataFrame(probs, columns=["Class", "Probability"]), width="stretch")
    else:
        # ---------- Batch ----------
        st.header("1. Batch upload")
        batch_files = st.file_uploader(
            "Upload multiple resumes (txt, csv, pdf)",
            type=["txt", "csv", "pdf"],
            accept_multiple_files=True,
            key="batch_upload",
        )
        batch_results = []
        if st.button("Run batch prediction", type="primary", key="run_batch") and batch_files:
            if not (MODEL_DIR / "model.joblib").exists():
                st.error("Train the model from the sidebar first.")
            else:
                prog = st.progress(0.0)
                for i, up in enumerate(batch_files):
                    try:
                        text = _extract_text(up)
                        if not text.strip():
                            batch_results.append({"file": up.name, "label": "—", "confidence": "—", "error": "Empty text"})
                        else:
                            pred_label, confidence, _ = run_predict(text.strip(), str(MODEL_DIR), threshold=threshold)
                            batch_results.append({"file": up.name, "label": pred_label, "confidence": f"{confidence:.2%}", "error": ""})
                            _add_history(up.name, pred_label, confidence, text[:200])
                    except Exception as e:
                        batch_results.append({"file": up.name, "label": "—", "confidence": "—", "error": str(e)})
                    prog.progress((i + 1) / len(batch_files))
                prog.empty()

        if batch_results:
            st.subheader("2. Batch results")
            df_batch = pd.DataFrame(batch_results)
            st.dataframe(df_batch, width="stretch")
            csv = df_batch.to_csv(index=False)
            st.download_button("Export predictions (CSV)", csv, file_name="resume_predictions.csv", mime="text/csv", key="dl_batch")

    # ---------- Prediction history ----------
    hist = st.session_state.get("prediction_history") or []
    if hist:
        with st.expander("View prediction history"):
            st.dataframe(pd.DataFrame(hist), width="stretch")

    # ---------- Result visualization ----------
    st.header("3. Result visualization")
    if (MODEL_DIR / "model.joblib").exists():
        try:
            mp = MODEL_DIR / "metrics.json"
            if mp.exists():
                with open(mp) as f:
                    metrics = json.load(f)
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
                c2.metric("Precision", f"{metrics.get('precision', 0):.2%}")
                c3.metric("Recall", f"{metrics.get('recall', 0):.2%}")
                c4.metric("F1", f"{metrics.get('f1', 0):.2%}")
                auc = metrics.get("roc_auc")
                c5.metric("AUC", f"{auc:.2%}" if auc is not None else "—")
                cv_mean = metrics.get("cv_mean_accuracy")
                cv_std = metrics.get("cv_std_accuracy")
                if cv_mean is not None:
                    st.caption(f"CV accuracy: {cv_mean:.2%} ± {cv_std or 0:.2%} ({metrics.get('cv_folds', 5)}-fold)")

                st.subheader("Confusion matrix")
                cm = np.array(metrics.get("confusion_matrix", []))
                classes = metrics.get("classes", ["not_fit", "fit"])
                if cm.size:
                    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
                    st.dataframe(cm_df, width="stretch")
                    import matplotlib.pyplot as plt
                    fpr = metrics.get("roc_fpr")
                    tpr = metrics.get("roc_tpr")
                    has_roc = fpr and tpr and auc is not None
                    nplots = 2 if has_roc else 1
                    fig, axes = plt.subplots(1, nplots, figsize=(5 * nplots, 4))
                    axes = [axes] if nplots == 1 else list(axes)
                    ax = axes[0]
                    ax.imshow(cm, cmap="Blues")
                    ax.set_xticks(range(len(classes)))
                    ax.set_yticks(range(len(classes)))
                    ax.set_xticklabels(classes)
                    ax.set_yticklabels(classes)
                    for i in range(cm.shape[0]):
                        for j in range(cm.shape[1]):
                            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("True")
                    ax.set_title("Confusion Matrix")
                    if has_roc:
                        ax2 = axes[1]
                        ax2.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
                        ax2.plot([0, 1], [0, 1], "k--")
                        ax2.set_xlabel("FPR")
                        ax2.set_ylabel("TPR")
                        ax2.set_title("ROC Curve")
                        ax2.legend()
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
            else:
                st.info("Run training to see metrics.")
        except Exception as e:
            st.error(f"Could not load metrics: {e}")
    else:
        st.info("Train the model from the sidebar to see evaluation metrics.")


if __name__ == "__main__":
    main()
