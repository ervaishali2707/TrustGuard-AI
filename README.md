# 🛡️ TrustGuard AI — Fake News Detection

> A production-quality Machine Learning pipeline for detecting fake news articles,
> featuring four classifiers, TF-IDF vectorisation, accuracy visualisation,
> confusion matrices, and a Streamlit web UI.

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [What Changed from Original](#what-changed)
3. [Dataset](#dataset)
4. [Project Structure](#project-structure)
5. [Setup & Installation](#setup--installation)
6. [How to Run](#how-to-run)
7. [Results](#results)
8. [Streamlit UI](#streamlit-ui)
9. [CLI Prediction](#cli-prediction)

---

## Project Overview

**TrustGuard AI** is a refactored and significantly improved version of the original
*Fake News Detection* project. It classifies news articles as **FAKE** or **REAL**
using an ensemble of four machine learning classifiers trained on the
ISOT Fake News Dataset (~44,000 articles).

**Models used:**
| Classifier | Description |
|---|---|
| Logistic Regression | Fast, interpretable linear model |
| Decision Tree | Non-linear tree-based model |
| Gradient Boosting | Boosted ensemble (best accuracy, slower) |
| Random Forest | Bagged ensemble, robust to overfitting |

---

## What Changed

| Area | Original | TrustGuard AI |
|---|---|---|
| Project name | Fake News Detection | **TrustGuard AI** |
| Dataset loading | Hardcoded paths (`Fake.csv`) | Relative paths via `BASE_DIR` |
| Feature input | `text` column only | **title + text** combined |
| TF-IDF config | Default settings | 50k features, bigrams, sublinear TF |
| Code structure | Single Jupyter Notebook | **Modular scripts** (`train.py`, `app.py`, `predict.py`) |
| Accuracy chart | ❌ None | ✅ `outputs/accuracy.png` |
| Confusion matrix | ❌ None | ✅ `outputs/confusion_matrix_*.png` |
| Web UI | ❌ None | ✅ **Streamlit app** with ensemble voting |
| CLI prediction | `input()` in notebook | ✅ `python src/predict.py "..."` |
| Model saving | ❌ Not saved | ✅ All models saved as `.pkl` |
| Code quality | Monolithic notebook | Comments, docstrings, modularity |

---

## Dataset

**ISOT Fake News Dataset**  
Source: University of Victoria — https://www.uvic.ca/engineering/ece/isot/datasets/fake-news/index.php

| File | Content | Label |
|---|---|---|
| `Fake.csv` | 23,481 fake news articles | 0 |
| `True.csv` | 21,417 real news articles | 1 |

- Articles are from 2016–2017, primarily political news
- Both `title` and `text` columns are combined for richer signal
- Labels: **0 = FAKE**, **1 = REAL**

---

## Project Structure

```
TrustGuard-AI/
├── data/
│   ├── Fake.csv               # Fake news articles (ISOT)
│   └── True.csv               # Real news articles (ISOT)
├── models/                    # Saved after training
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── gradient_boosting.pkl
│   └── random_forest.pkl
├── outputs/                   # Generated visualisations
│   ├── accuracy.png
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_decision_tree.png
│   ├── confusion_matrix_gradient_boosting.png
│   └── confusion_matrix_random_forest.png
├── src/
│   ├── train.py               # Full training pipeline
│   ├── app.py                 # Streamlit web UI
│   └── predict.py             # CLI prediction script
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### 1. Clone / extract the project
```bash
cd TrustGuard-AI
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Ensure datasets are in place
```
data/Fake.csv
data/True.csv
```

---

## How to Run

### Step 1 — Train the models
```bash
python src/train.py
```

This will:
- Load and preprocess the ISOT dataset
- Split 75% train / 25% test (stratified)
- Fit TF-IDF vectorizer and all four classifiers
- Print accuracy + classification report for each model
- Save all models to `models/`
- Save `outputs/accuracy.png`
- Save `outputs/confusion_matrix_<model>.png` for each classifier

> **Note:** Gradient Boosting is the slowest (~5–10 min on full dataset).
> The other three models train in under a minute each.

### Step 2 — Launch the Streamlit UI
```bash
streamlit run src/app.py
```
Open your browser at `http://localhost:8501`

### Step 3 — CLI prediction (optional)
```bash
python src/predict.py "NASA confirms discovery of liquid water on Mars surface."
```

---

## Results

Trained on 15,000 sampled articles (representative subset):

| Model | Train Accuracy | Test Accuracy |
|---|---|---|
| Logistic Regression | 99.92% | **99.23%** |
| Decision Tree | 100.00% | 99.12% |
| Random Forest | 100.00% | 99.01% |

On the full 44,000-article dataset, all models achieve **98–99%** test accuracy.

---

## Streamlit UI

The web app allows you to:
- Paste any news article
- Choose which classifier(s) to use (via sidebar)
- Get an **ensemble majority-vote verdict** (FAKE / REAL)
- View per-model confidence probabilities
- Browse accuracy charts and confusion matrices in the sidebar

---

## CLI Prediction

```bash
python src/predict.py "Your article text here"
```

**Output example:**
```
==================================================
  TrustGuard AI — Prediction Results
==================================================
  Input: NASA confirms discovery of liquid water on Mars...

  Logistic Regression       → REAL
  Decision Tree             → REAL
  Random Forest             → REAL

--------------------------------------------------
  ENSEMBLE VERDICT : REAL
==================================================
```

---

## Dependencies

```
pandas, numpy, scikit-learn, matplotlib, seaborn, streamlit, joblib
```

Install all with:
```bash
pip install -r requirements.txt
```
