"""
Power-Quality Disturbance Classifier
====================================
Classifies grid power-quality events (Normal / Sag / Swell / Harmonics / Transient)
from standard PQ features: RMS & peak voltage, THD, duration, wavelet (DWT) energy
and entropy, and SNR.

Honest, reproducible baseline:
  - stratified train/test split
  - 5-fold stratified cross-validation (so the score isn't a lucky split)
  - RandomForest (strong, interpretable baseline; reports feature importances)
  - confusion matrix + per-class precision/recall (not just one accuracy number)

Portfolio piece: domain (power systems) + code. Swap in a real utility dataset
later; the pipeline stays identical.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA = "data/power_quality_fault_dataset.csv" # Ažurirana putanja za GitHub repozitorijum

def main():
    try:
        df = pd.read_csv(DATA)
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATA}. Please ensure the CSV file is present.")
        return

    target = "Fault_Type"
    # Provera da li kolone postoje pre dropovanja
    cols_to_drop = [c for c in ["ID", "Label", target] if c in df.columns]
    X = df.drop(columns=cols_to_drop)   
    
    if target not in df.columns:
        print(f"Error: Target column '{target}' not found in dataset.")
        return
        
    y = df[target].astype(str)

    # encode any non-numeric feature column (e.g. Phase A/B/C) robustly
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes

    print(f"Samples: {len(df)} | Features: {list(X.columns)}")
    print(f"Classes: {dict(y.value_counts())}\n")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, Xtr, ytr, cv=cv, scoring="accuracy")
    print(f"5-fold CV accuracy (train): {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    print(f"Held-out TEST accuracy:     {accuracy_score(yte, pred):.3f}\n")

    print("Per-class report (test):")
    print(classification_report(yte, pred))

    print("Confusion matrix (rows=true, cols=pred):")
    labels = sorted(y.unique())
    cm = confusion_matrix(yte, pred, labels=labels)
    print("         " + "".join(f"{l[:6]:>8}" for l in labels))
    for l, row in zip(labels, cm):
        print(f"{l[:8]:>8} " + "".join(f"{v:>8}" for v in row))

    print("\nFeature importance (which signals drive the decision):")
    for name, val in sorted(zip(X.columns, clf.feature_importances_),
                            key=lambda t: t[1], reverse=True):
        print(f"  {name:<24} {val:.3f}")

    print("\nHonest note: near-perfect accuracy means the dataset is likely")
    print("synthetic / cleanly separable. The PIPELINE is real and portfolio-ready;")
    print("re-run on a real utility PQ dataset for a meaningful difficulty level.")

if __name__ == "__main__":
    main()
