#!/usr/bin/env python3
"""
Mutation Predictor
===================
Predicts mutation status (mutated vs. wild-type) for a gene of interest
from a sample's gene expression profile, using a machine-learning
classifier trained on labeled expression data.

Input:
    --expression   CSV/TSV, samples x genes (first column = sample ID)
    --labels       CSV/TSV with two columns: sample ID, mutation status
                    (0/1, True/False, or Mutated/Wild-type, etc.)
    OR a single combined file via --data where the label column is
    identified with --label-col.

Output:
    - Accuracy, ROC-AUC, classification report, confusion matrix (stdout + CSV)
    - Feature importance / top predictive genes (CSV + bar chart PNG)
    - Optional prediction on new unlabeled samples via --predict

Usage:
    python mutation_predictor.py --expression expr.csv --labels labels.csv \
        --out-prefix results/mutation_predictor

    python mutation_predictor.py --data combined.csv --label-col TP53_mutated \
        --out-prefix results/tp53_predictor

    python mutation_predictor.py --expression expr.csv --labels labels.csv \
        --predict new_samples.csv --out-prefix results/mutation_predictor
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    RocCurveDisplay,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Predict gene mutation status from expression data."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--expression", help="CSV/TSV of expression data (samples x genes)."
    )
    src.add_argument(
        "--data",
        help="Single combined CSV/TSV containing expression columns plus a label column.",
    )
    p.add_argument(
        "--labels",
        help="CSV/TSV with sample ID + mutation status column (required with --expression).",
    )
    p.add_argument(
        "--label-col",
        default="mutation_status",
        help="Name of the mutation-status column (in --labels file, or in --data). "
        "Default: mutation_status",
    )
    p.add_argument(
        "--sample-col",
        default=None,
        help="Name of the sample-ID column. Default: first column of each file.",
    )
    p.add_argument(
        "--model",
        choices=["rf", "logreg", "auto"],
        default="auto",
        help="Classifier to use. 'auto' picks the better of rf/logreg by 5-fold CV AUC. Default: auto",
    )
    p.add_argument(
        "--test-size", type=float, default=0.25, help="Test split fraction. Default: 0.25"
    )
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument(
        "--top-n", type=int, default=20, help="Number of top predictive genes to plot. Default: 20"
    )
    p.add_argument(
        "--predict",
        default=None,
        help="Optional CSV/TSV of new, unlabeled samples (same genes) to predict on.",
    )
    p.add_argument(
        "--out-prefix",
        default="mutation_predictor",
        help="Prefix for output files. Default: mutation_predictor",
    )
    return p.parse_args()


def read_table(path):
    sep = "\t" if path.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep)


def coerce_binary(series):
    """Coerce a label column of varied encodings into {0, 1} ints."""
    if series.dtype == bool:
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        uniq = sorted(series.dropna().unique().tolist())
        if set(uniq) <= {0, 1}:
            return series.astype(int)
        raise ValueError(f"Numeric label column has non-binary values: {uniq}")

    mapping = {}
    for val in series.dropna().unique():
        low = str(val).strip().lower()
        if low in {"1", "true", "mutated", "mutant", "yes", "y"}:
            mapping[val] = 1
        elif low in {"0", "false", "wild-type", "wildtype", "wt", "no", "n"}:
            mapping[val] = 0
        else:
            raise ValueError(
                f"Cannot interpret label value '{val}' as binary mutation status. "
                "Expected 0/1, True/False, Mutated/Wild-type, or similar."
            )
    return series.map(mapping).astype(int)


def load_data(args):
    if args.data:
        df = read_table(args.data)
        sample_col = args.sample_col or df.columns[0]
        if args.label_col not in df.columns:
            sys.exit(f"Error: label column '{args.label_col}' not found in --data.")
        y = coerce_binary(df[args.label_col])
        X = df.drop(columns=[sample_col, args.label_col], errors="ignore")
        samples = df[sample_col]
    else:
        if not args.labels:
            sys.exit("Error: --labels is required when using --expression.")
        expr = read_table(args.expression)
        lab = read_table(args.labels)

        expr_sample_col = args.sample_col or expr.columns[0]
        lab_sample_col = lab.columns[0]

        if args.label_col not in lab.columns:
            if lab.shape[1] == 2:
                label_col = [c for c in lab.columns if c != lab_sample_col][0]
            else:
                sys.exit(
                    f"Error: label column '{args.label_col}' not found in --labels file."
                )
        else:
            label_col = args.label_col

        merged = expr.merge(
            lab[[lab_sample_col, label_col]],
            left_on=expr_sample_col,
            right_on=lab_sample_col,
            how="inner",
        )
        if merged.empty:
            sys.exit("Error: no overlapping sample IDs between expression and labels files.")

        y = coerce_binary(merged[label_col])
        drop_cols = {expr_sample_col, lab_sample_col, label_col}
        X = merged.drop(columns=[c for c in drop_cols if c in merged.columns])
        samples = merged[expr_sample_col]

    X = X.select_dtypes(include=[np.number])
    if X.shape[1] == 0:
        sys.exit("Error: no numeric expression columns found.")
    if X.shape[0] < 10:
        sys.exit(f"Error: only {X.shape[0]} samples after merging; need at least 10.")

    return X, y, samples


def build_model(kind, random_state):
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=random_state, n_jobs=-1
        )
    return LogisticRegression(max_iter=2000, random_state=random_state)


def select_model(X_train, y_train, random_state):
    candidates = {"rf": build_model("rf", random_state), "logreg": build_model("logreg", random_state)}
    scores = {}
    for name, model in candidates.items():
        try:
            cv = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
            scores[name] = cv.mean()
        except ValueError:
            scores[name] = -np.inf
    best = max(scores, key=scores.get)
    print(f"Model selection (5-fold CV ROC-AUC): {scores}")
    print(f"Selected model: {best}")
    return best


def main():
    args = parse_args()
    out_dir = os.path.dirname(args.out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    X, y, samples = load_data(args)

    if y.nunique() < 2:
        sys.exit("Error: labels contain only one class; cannot train a classifier.")

    print(f"Loaded {X.shape[0]} samples x {X.shape[1]} genes. "
          f"Mutated={int(y.sum())}, Wild-type={int((y == 0).sum())}")

    X_train, X_test, y_train, y_test, samp_train, samp_test = train_test_split(
        X, y, samples, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_p = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_p = scaler.transform(imputer.transform(X_test))

    model_kind = args.model
    if model_kind == "auto":
        model_kind = select_model(X_train_p, y_train, args.random_state)

    model = build_model(model_kind, args.random_state)
    model.fit(X_train_p, y_train)

    y_pred = model.predict(X_test_p)
    y_proba = model.predict_proba(X_test_p)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except ValueError:
        auc = float("nan")

    print(f"\nTest accuracy: {acc:.3f}")
    print(f"Test ROC-AUC:  {auc:.3f}")
    print("\nClassification report:")
    report = classification_report(y_test, y_pred, target_names=["Wild-type", "Mutated"])
    print(report)

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=["True WT", "True Mutated"], columns=["Pred WT", "Pred Mutated"])
    cm_path = f"{args.out_prefix}_confusion_matrix.csv"
    cm_df.to_csv(cm_path)
    print(f"Confusion matrix written to {cm_path}")

    report_path = f"{args.out_prefix}_classification_report.txt"
    with open(report_path, "w") as fh:
        fh.write(f"Model: {model_kind}\nAccuracy: {acc:.4f}\nROC-AUC: {auc:.4f}\n\n{report}")
    print(f"Classification report written to {report_path}")

    predictions_df = pd.DataFrame(
        {
            "sample": samp_test.values,
            "true_label": y_test.values,
            "predicted_label": y_pred,
            "predicted_probability": y_proba,
        }
    )
    pred_path = f"{args.out_prefix}_test_predictions.csv"
    predictions_df.to_csv(pred_path, index=False)
    print(f"Test-set predictions written to {pred_path}")

    if model_kind == "rf":
        importances = pd.Series(model.feature_importances_, index=X.columns)
    else:
        importances = pd.Series(np.abs(model.coef_[0]), index=X.columns)
    importances = importances.sort_values(ascending=False)

    imp_path = f"{args.out_prefix}_feature_importance.csv"
    importances.rename("importance").to_csv(imp_path)
    print(f"Feature importance written to {imp_path}")

    top = importances.head(args.top_n).iloc[::-1]
    plt.figure(figsize=(8, max(4, 0.3 * len(top))))
    plt.barh(top.index, top.values, color="#4C72B0")
    plt.xlabel("Importance")
    plt.title(f"Top {len(top)} genes predictive of mutation status ({model_kind})")
    plt.tight_layout()
    fig_path = f"{args.out_prefix}_feature_importance.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Feature importance plot written to {fig_path}")

    if not np.isnan(auc):
        RocCurveDisplay.from_predictions(y_test, y_proba)
        plt.title(f"ROC curve ({model_kind}, AUC={auc:.3f})")
        plt.tight_layout()
        roc_path = f"{args.out_prefix}_roc_curve.png"
        plt.savefig(roc_path, dpi=150)
        plt.close()
        print(f"ROC curve written to {roc_path}")

    if args.predict:
        new_df = read_table(args.predict)
        new_sample_col = args.sample_col or new_df.columns[0]
        new_samples = new_df[new_sample_col]
        new_X = new_df.drop(columns=[new_sample_col], errors="ignore").select_dtypes(include=[np.number])
        new_X = new_X.reindex(columns=X.columns, fill_value=np.nan)
        new_X_p = scaler.transform(imputer.transform(new_X))
        new_pred = model.predict(new_X_p)
        new_proba = model.predict_proba(new_X_p)[:, 1]
        out_df = pd.DataFrame(
            {
                "sample": new_samples.values,
                "predicted_label": new_pred,
                "predicted_probability": new_proba,
            }
        )
        new_pred_path = f"{args.out_prefix}_new_predictions.csv"
        out_df.to_csv(new_pred_path, index=False)
        print(f"Predictions for new samples written to {new_pred_path}")


if __name__ == "__main__":
    main()
