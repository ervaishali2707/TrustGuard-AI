"""
TrustGuard AI — Fake News Detection Training Pipeline
======================================================
Dataset  : ISOT Fake News Dataset (Fake.csv + True.csv)
Labels   : 0 = FAKE  |  1 = REAL
Features : TF-IDF on combined title + body text (50k features, bigrams)
Models   : Logistic Regression, Decision Tree, Gradient Boosting*, Random Forest
           (* GB commented out by default — slow on large datasets.
              Uncomment the GB block in get_models() to enable it.)

Outputs
-------
  models/tfidf_vectorizer.pkl
  models/logistic_regression.pkl
  models/decision_tree.pkl
  models/gradient_boosting.pkl   (if enabled)
  models/random_forest.pkl
  outputs/accuracy.png
  outputs/confusion_matrix_<model>.png
"""

import os, re, string, joblib, warnings
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─── 1. Data Loading ──────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    """Load ISOT CSVs, assign labels, combine title+text, shuffle."""
    print("[1/5] Loading dataset ...")
    df_fake = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv")); df_fake["label"] = 0
    df_true = pd.read_csv(os.path.join(DATA_DIR, "True.csv")); df_true["label"] = 1
    df = pd.concat([df_fake, df_true], ignore_index=True)
    df["text"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df[["text", "label"]].sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"    Total: {len(df):,}  |  FAKE: {df['label'].eq(0).sum():,}  |  REAL: {df['label'].eq(1).sum():,}")
    return df


# ─── 2. Text Preprocessing ────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Lowercase, strip URLs, HTML, punctuation, numeric tokens."""
    text = text.lower()
    text = re.sub(r"\[.*?\]", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>+", " ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\w*\d\w*", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/5] Preprocessing text ...")
    df = df.copy()
    df["text"] = df["text"].apply(clean_text)
    df = df[df["text"].str.strip().ne("")]
    print(f"    Samples after cleaning: {len(df):,}")
    return df


# ─── 3. Feature Extraction & Split ───────────────────────────────────────────
def split_and_vectorize(df: pd.DataFrame):
    """Stratified 75/25 split → fit TF-IDF on train only."""
    print("[3/5] Splitting & vectorising ...")
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )
    print(f"    Train: {len(x_train):,}  |  Test: {len(x_test):,}")

    vec = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True)
    xv_train = vec.fit_transform(x_train)
    xv_test  = vec.transform(x_test)
    joblib.dump(vec, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    print("    TF-IDF vectorizer saved.")
    return xv_train, xv_test, y_train, y_test


# ─── 4. Model Definitions ────────────────────────────────────────────────────
def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=5.0, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=20, random_state=42),
        # Uncomment below to enable Gradient Boosting (slow on large datasets):
        # "Gradient Boosting":   GradientBoostingClassifier(
        #                            n_estimators=150, learning_rate=0.1,
        #                            max_depth=5, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    }


# ─── 5. Train & Evaluate ─────────────────────────────────────────────────────
def train_and_evaluate(models, xv_train, xv_test, y_train, y_test) -> list:
    print("[4/5] Training models ...\n")
    results = []
    for name, model in models.items():
        print(f"  ▶  {name}")
        model.fit(xv_train, y_train)
        y_pred    = model.predict(xv_test)
        train_acc = accuracy_score(y_train, model.predict(xv_train))
        test_acc  = accuracy_score(y_test,  y_pred)
        print(f"     Train Accuracy : {train_acc:.4f}")
        print(f"     Test  Accuracy : {test_acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["FAKE","REAL"], digits=4))
        safe = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(MODEL_DIR, f"{safe}.pkl"))
        print(f"     Saved → models/{safe}.pkl\n")
        results.append({"Model": name, "Train Accuracy": train_acc,
                        "Test Accuracy": test_acc, "y_pred": y_pred})
    return results


# ─── 6. Accuracy Chart ───────────────────────────────────────────────────────
def plot_accuracy(results: list):
    names  = [r["Model"]          for r in results]
    trains = [r["Train Accuracy"] for r in results]
    tests  = [r["Test Accuracy"]  for r in results]
    x = np.arange(len(names)); w = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - w/2, trains, w, label="Train Accuracy", color="#4C72B0", alpha=0.87)
    b2 = ax.bar(x + w/2, tests,  w, label="Test Accuracy",  color="#DD8452", alpha=0.87)
    ax.set_xlabel("Classifier", fontsize=12); ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("TrustGuard AI — Train vs Test Accuracy", fontsize=14, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right", fontsize=10)
    ax.set_ylim(0.80, 1.02); ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    for bar in list(b1) + list(b2):
        ax.annotate(f"{bar.get_height():.2%}",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "accuracy.png")
    plt.savefig(out, dpi=150); plt.close()
    print(f"    Accuracy chart → {out}")


# ─── 7. Confusion Matrices ───────────────────────────────────────────────────
def plot_confusion_matrices(results: list, y_test):
    for r in results:
        cm = confusion_matrix(y_test, r["y_pred"])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["FAKE","REAL"], yticklabels=["FAKE","REAL"],
                    linewidths=0.5, ax=ax)
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("Actual Label",    fontsize=12)
        ax.set_title(f"TrustGuard AI — {r['Model']}\nConfusion Matrix",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        safe = r["Model"].lower().replace(" ", "_")
        out  = os.path.join(OUTPUT_DIR, f"confusion_matrix_{safe}.png")
        plt.savefig(out, dpi=150); plt.close()
        print(f"    Confusion matrix → {out}")


# ─── Entry Point ─────────────────────────────────────────────────────────────
def main():
    print("=" * 62)
    print("  TrustGuard AI — Fake News Detection  |  Training Pipeline")
    print("=" * 62 + "\n")
    df                                  = load_data()
    df                                  = preprocess(df)
    xv_train, xv_test, y_train, y_test = split_and_vectorize(df)
    models                             = get_models()
    results                            = train_and_evaluate(models, xv_train, xv_test, y_train, y_test)
    print("[5/5] Generating visualisations ...")
    plot_accuracy(results)
    plot_confusion_matrices(results, y_test)
    print("\n" + "=" * 62)
    print("  Training complete!")
    print(f"  Models   → {MODEL_DIR}/")
    print(f"  Charts   → {OUTPUT_DIR}/")
    print("=" * 62)

if __name__ == "__main__":
    main()
