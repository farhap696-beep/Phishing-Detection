"""train_model.py - clean the dataset, train + evaluate a Random Forest, save everything.

Usage:
    python train_model.py                                   # uses dataset/phishing_dataset.csv
    python train_model.py --data path/to.csv --phishing-value 0 --url-col URL --label-col label
All metrics are computed from predictions on a held-out test set.
"""
import argparse
import json
import os
import sys
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split

from feature_extraction import FEATURE_NAMES
from utils.preprocessing import build_feature_matrix, load_and_clean

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
NAVY, BLUE = "#0b1b3a", "#3b82f6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE, "dataset", "phishing_dataset.csv"))
    ap.add_argument("--url-col"); ap.add_argument("--label-col")
    ap.add_argument("--phishing-value", type=float, default=0,
                    help="numeric label that means PHISHING (default 1). Some datasets use 0.")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--model-out", default=os.path.join(BASE, "models", "random_forest_model.pkl"))
    a = ap.parse_args()

    if not os.path.exists(a.data):
        sys.exit(f"Dataset not found: {a.data}\nSee README.md ('Dataset') for where to get one and the CSV format.")

    df = load_and_clean(a.data, a.url_col, a.label_col, a.phishing_value)
    counts = df["label"].value_counts().to_dict()
    print(f"Clean rows: {len(df)}  phishing={counts.get(1, 0)}  legitimate={counts.get(0, 0)}")
    if min(counts.get(0, 0), counts.get(1, 0)) < 20:
        sys.exit("Need at least 20 examples of EACH class to train and evaluate. Check --phishing-value.")

    X = build_feature_matrix(df["url"]); y = df["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=a.test_size, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=a.trees, random_state=42, n_jobs=-1, class_weight="balanced")
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)
    cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
    metrics = {
        "accuracy": accuracy_score(y_te, y_pred), "precision": precision_score(y_te, y_pred, zero_division=0),
        "recall": recall_score(y_te, y_pred, zero_division=0), "f1": f1_score(y_te, y_pred, zero_division=0),
    }
    report_txt = classification_report(y_te, y_pred, target_names=["Legitimate", "Phishing"], zero_division=0)
    report_dict = classification_report(y_te, y_pred, target_names=["Legitimate", "Phishing"], output_dict=True, zero_division=0)
    print(report_txt)

    os.makedirs(OUT, exist_ok=True)
    # confusion matrix figure
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Phishing"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix (test set)"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=200); plt.close(fig)
    # metrics bar chart
    fig, ax = plt.subplots(figsize=(6, 3.8))
    names = ["Accuracy", "Precision", "Recall", "F1 Score"]; vals = [metrics[k] for k in ("accuracy", "precision", "recall", "f1")]
    bars = ax.bar(names, vals, color=BLUE); ax.set_ylim(0, 1.08); ax.set_title("Model metrics (test set)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "model_metrics.png"), dpi=200); plt.close(fig)
    # feature importance figure
    imp = pd.Series(model.feature_importances_, index=FEATURE_NAMES).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 6)); imp.plot(kind="barh", color=BLUE, ax=ax)
    ax.set_title("Feature importance (Random Forest)"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=200); plt.close(fig)

    summary = {
        "trained_at": datetime.now().isoformat(timespec="seconds"), "dataset_file": os.path.basename(a.data),
        "rows_total": int(len(df)), "rows_phishing": int(counts.get(1, 0)), "rows_legitimate": int(counts.get(0, 0)),
        "rows_train": int(len(X_tr)), "rows_test": int(len(X_te)), "n_trees": a.trees,
        "metrics": metrics, "confusion_matrix": cm.tolist(), "classification_report": report_dict,
        "classification_report_text": report_txt,
        "feature_importance": {k: float(v) for k, v in imp.sort_values(ascending=False).items()},
    }
    with open(os.path.join(OUT, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.makedirs(os.path.dirname(a.model_out), exist_ok=True)
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES, "trained_at": summary["trained_at"]}, a.model_out)
    print("Saved model ->", a.model_out)
    print({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
