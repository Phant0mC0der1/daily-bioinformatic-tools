#!/usr/bin/env python3
"""
Cancer Classifier
------------------
Trains a Random Forest classifier on gene expression data to predict
tumour subtype.

Input:
    A CSV/TSV file where rows are samples and columns are genes, plus one
    column giving the known tumour subtype label for each sample (used for
    training/evaluation). Missing feature values are median-imputed.

Output:
    - Trained model performance report (accuracy, precision/recall/F1,
      confusion matrix) printed to stdout and saved as a text file.
    - A CSV of predicted subtypes for a held-out test split (or for a
      separate unlabeled file, if --predict is given).
    - A bar chart of feature importances for the top N genes (PNG).

Usage:
    python cancer_classifier.py --input expression.csv --label subtype \
        --sample-col sample_id --out-dir results

    # Predict subtypes for new, unlabeled samples using a model trained on
    # the training file:
    python cancer_classifier.py --input expression.csv --label subtype \
        --sample-col sample_id --predict new_samples.csv --out-dir results
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def parse_args():
    p = argparse.ArgumentParser(
        description="Train a Random Forest to predict tumour subtype from gene expression."
    )
    p.add_argument("--input", required=True, help="CSV/TSV of expression data + label column.")
    p.add_argument("--label", required=True, help="Column name holding the tumour subtype label.")
    p.add_argument("--sample-col", default=None, help="Optional column name holding sample IDs (excluded from features).")
    p.add_argument("--predict", default=None, help="Optional CSV/TSV of unlabeled samples to classify with the trained model.")
    p.add_argument("--test-size", type=float, default=0.25, help="Fraction of data held out for evaluation (default 0.25).")
    p.add_argument("--n-estimators", type=int, default=500, help="Number of trees in the forest (default 500).")
    p.add_argument("--top-n", type=int, default=20, help="Number of top genes to show in the feature importance plot (default 20).")
    p.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility (default 42).")
    p.add_argument("--out-dir", default=".", help="Directory to write outputs to (default current directory).")
    return p.parse_args()


def load_table(path):
    sep = "\t" if str(path).lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep)


def split_features_labels(df, label_col, sample_col):
    if label_col not in df.columns:
        sys.exit(f"Error: label column '{label_col}' not found in input. Columns: {list(df.columns)}")
    drop_cols = [label_col]
    if sample_col:
        if sample_col not in df.columns:
            sys.exit(f"Error: sample column '{sample_col}' not found in input.")
        drop_cols.append(sample_col)
    X = df.drop(columns=drop_cols)
    y = df[label_col]
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        sys.exit(f"Error: non-numeric feature columns found (expected gene expression values): {non_numeric}")
    return X, y


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_table(args.input)
    X, y = split_features_labels(df, args.label, args.sample_col)

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y_encoded, test_size=args.test_size,
        random_state=args.random_state, stratify=y_encoded,
    )

    clf = RandomForestClassifier(
        n_estimators=args.n_estimators, random_state=args.random_state, n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=encoder.classes_, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    report_path = out_dir / "cancer_classifier_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(report + "\n")
        f.write("Confusion matrix (rows=true, cols=predicted):\n")
        f.write(f"Classes: {list(encoder.classes_)}\n")
        f.write(np.array2string(cm) + "\n")

    print(f"Accuracy: {acc:.4f}")
    print(report)
    print(f"Report written to {report_path}")

    test_predictions = pd.DataFrame({
        "true_label": encoder.inverse_transform(y_test),
        "predicted_label": encoder.inverse_transform(y_pred),
    })
    test_pred_path = out_dir / "cancer_classifier_test_predictions.csv"
    test_predictions.to_csv(test_pred_path, index=False)
    print(f"Test-set predictions written to {test_pred_path}")

    importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    top_importances = importances.head(args.top_n)

    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(top_importances))))
    top_importances.iloc[::-1].plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_xlabel("Feature importance")
    ax.set_title(f"Top {len(top_importances)} genes by importance (Random Forest)")
    fig.tight_layout()
    plot_path = out_dir / "cancer_classifier_feature_importance.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Feature importance plot written to {plot_path}")

    if args.predict:
        new_df = load_table(args.predict)
        new_sample_ids = new_df[args.sample_col] if args.sample_col and args.sample_col in new_df.columns else None
        drop_cols = [c for c in [args.label, args.sample_col] if c and c in new_df.columns]
        new_X = new_df.drop(columns=drop_cols)
        missing_cols = set(X.columns) - set(new_X.columns)
        if missing_cols:
            sys.exit(f"Error: --predict file is missing expected gene columns: {sorted(missing_cols)}")
        new_X = new_X[X.columns]
        new_X_imputed = pd.DataFrame(imputer.transform(new_X), columns=X.columns, index=new_X.index)
        new_preds = clf.predict(new_X_imputed)
        new_labels = encoder.inverse_transform(new_preds)

        pred_df = pd.DataFrame({"predicted_subtype": new_labels})
        if new_sample_ids is not None:
            pred_df.insert(0, args.sample_col, new_sample_ids.values)
        pred_out_path = out_dir / "cancer_classifier_new_predictions.csv"
        pred_df.to_csv(pred_out_path, index=False)
        print(f"Predictions for {args.predict} written to {pred_out_path}")


if __name__ == "__main__":
    main()
