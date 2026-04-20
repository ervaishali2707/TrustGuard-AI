"""
TrustGuard AI — CLI Prediction Script
=======================================
Usage:
    python src/predict.py "Your news article text here"
"""

import os
import re
import sys
import string
import joblib

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree":       "decision_tree.pkl",
    "Gradient Boosting":   "gradient_boosting.pkl",
    "Random Forest":       "random_forest.pkl",
}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\[.*?\]", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>+", " ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\w*\d\w*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict(article: str):
    vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    if not os.path.exists(vec_path):
        print("ERROR: Vectorizer not found. Run `python src/train.py` first.")
        sys.exit(1)

    vectorizer = joblib.load(vec_path)
    cleaned    = clean_text(article)
    xv         = vectorizer.transform([cleaned])

    print("\n" + "=" * 50)
    print("  TrustGuard AI — Prediction Results")
    print("=" * 50)
    print(f"  Input: {article[:80]}{'...' if len(article) > 80 else ''}\n")

    votes = {"FAKE": 0, "REAL": 0}
    for name, fname in MODEL_FILES.items():
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            print(f"  [{name}] model not found, skipping.")
            continue
        model     = joblib.load(path)
        pred      = model.predict(xv)[0]
        label_str = "REAL" if pred == 1 else "FAKE"
        votes[label_str] += 1
        print(f"  {name:25s} → {label_str}")

    verdict = "REAL" if votes["REAL"] >= votes["FAKE"] else "FAKE"
    print("\n" + "-" * 50)
    print(f"  ENSEMBLE VERDICT : {verdict}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py \"<article text>\"")
        sys.exit(1)
    predict(" ".join(sys.argv[1:]))
