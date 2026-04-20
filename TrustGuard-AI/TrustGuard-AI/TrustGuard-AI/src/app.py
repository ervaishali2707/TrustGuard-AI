"""
TrustGuard AI — Streamlit Web App
==================================
Interactive UI for fake-news detection.
Run with:  streamlit run src/app.py
"""

import os
import re
import string
import joblib
import numpy as np
import streamlit as st

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")

MODEL_FILES = {
    "Logistic Regression":  "logistic_regression.pkl",
    "Decision Tree":        "decision_tree.pkl",
    "Gradient Boosting":    "gradient_boosting.pkl",   # optional – train with --full flag
    "Random Forest":        "random_forest.pkl",
}


# ─────────────────────────────────────────────
# Text preprocessing (mirrors train.py)
# ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\[.*?\]", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>+", " ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\w*\d\w*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────
# Load models (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    if not os.path.exists(vec_path):
        return None, {}
    vectorizer = joblib.load(vec_path)
    models = {}
    for label, fname in MODEL_FILES.items():
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path):
            models[label] = joblib.load(path)
    return vectorizer, models


# ─────────────────────────────────────────────
# App Layout
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TrustGuard AI",
    page_icon="🛡️",
    layout="wide",
)

# ── Header ──────────────────────────────────
st.markdown(
    """
    <div style='text-align:center; padding: 1rem 0'>
        <h1 style='color:#1a73e8;'>🛡️ TrustGuard AI</h1>
        <p style='font-size:1.1rem; color:#555;'>
            Fake News Detection powered by Machine Learning
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.divider()

# ── Load Artifacts ───────────────────────────
vectorizer, models = load_artifacts()

if vectorizer is None or not models:
    st.error(
        "⚠️  Trained models not found. "
        "Please run `python src/train.py` first to train and save the models."
    )
    st.stop()

# ── Sidebar ──────────────────────────────────
with st.sidebar:
    st.header("⚙️  Settings")
    selected_models = st.multiselect(
        "Select classifier(s)",
        options=list(models.keys()),
        default=list(models.keys()),
    )
    st.divider()
    st.subheader("📊  Accuracy Chart")
    acc_img = os.path.join(OUT_DIR, "accuracy.png")
    if os.path.exists(acc_img):
        st.image(acc_img, use_column_width=True)
    else:
        st.caption("Run train.py to generate this chart.")

    st.subheader("🔲  Confusion Matrices")
    for label in models:
        safe = label.lower().replace(" ", "_")
        cm_img = os.path.join(OUT_DIR, f"confusion_matrix_{safe}.png")
        if os.path.exists(cm_img):
            with st.expander(label):
                st.image(cm_img, use_column_width=True)

# ── Main Panel ───────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("📰  Enter News Article")
    article = st.text_area(
        "Paste the news headline or full article text below:",
        height=250,
        placeholder="e.g. Scientists confirm water found on Mars surface …",
    )
    predict_btn = st.button("🔍  Analyse Article", type="primary")

with col2:
    st.subheader("🧠  Results")

    if predict_btn:
        if not article.strip():
            st.warning("Please paste some article text first.")
        elif not selected_models:
            st.warning("Please select at least one classifier from the sidebar.")
        else:
            cleaned = clean_text(article)
            xv = vectorizer.transform([cleaned])

            votes = {"FAKE": 0, "REAL": 0}
            model_outputs = {}

            for name in selected_models:
                model = models[name]
                pred = model.predict(xv)[0]
                prob = None
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(xv)[0]
                label_str = "REAL" if pred == 1 else "FAKE"
                votes[label_str] += 1
                model_outputs[name] = (label_str, prob)

            # Verdict
            verdict = "REAL" if votes["REAL"] >= votes["FAKE"] else "FAKE"
            if verdict == "FAKE":
                st.error("🚨  **Verdict: FAKE NEWS**")
            else:
                st.success("✅  **Verdict: REAL NEWS**")

            st.caption(
                f"Ensemble vote — REAL: {votes['REAL']}, FAKE: {votes['FAKE']} "
                f"(out of {len(selected_models)} models)"
            )

            st.divider()
            st.markdown("**Per-model breakdown:**")
            for name, (label_str, prob) in model_outputs.items():
                icon = "✅" if label_str == "REAL" else "🚨"
                col_a, col_b = st.columns([2, 3])
                col_a.markdown(f"{icon} **{name}**")
                if prob is not None:
                    confidence = prob[1] if label_str == "REAL" else prob[0]
                    col_b.progress(float(confidence), text=f"{label_str} ({confidence:.1%})")
                else:
                    col_b.markdown(f"*{label_str}*")
    else:
        st.info("Enter article text and click **Analyse Article** to get predictions.")

# ── About ─────────────────────────────────────
st.divider()
with st.expander("ℹ️  About TrustGuard AI"):
    st.markdown(
        """
        **TrustGuard AI** uses the [ISOT Fake News Dataset](https://www.uvic.ca/engineering/ece/isot/datasets/fake-news/index.php)
        containing ~44,000 labelled news articles.

        **Pipeline:**
        1. Combined title + body text is cleaned and normalised.
        2. TF-IDF (50k features, unigrams + bigrams, sublinear TF) converts text to vectors.
        3. Four classifiers are trained: Logistic Regression, Decision Tree, Gradient Boosting, Random Forest.
        4. An ensemble majority-vote determines the final verdict.

        **Dataset:** ISOT Fake News Dataset  
        **Labels:** 0 = FAKE · 1 = REAL  
        **Train/Test split:** 75% / 25% (stratified)
        """
    )
