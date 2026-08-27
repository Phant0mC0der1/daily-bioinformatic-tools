#!/usr/bin/env python3
"""
Feature Importance Explorer
----------------------------
Trains an XGBoost model on a gene-expression matrix (samples x genes,
plus a label column) and reports/plots the most important genes driving
the prediction.

Input:
    A CSV/TSV file where each row is a sample, each column (except the
    label column and an optional sample-ID column) is a gene's
    expression value, and one column holds the class/label to predict
    (e.g. tumour subtype, treatment response, condition).

Output:
    - A ranked CSV of genes by importance score.
    - A horizontal bar chart (PNG) of the top-N most important genes.
    - Console summary: model type, accuracy (classification) or R^2
      (regression), and the top genes.

Usage:
    python feature_importance_explorer.py --input expression.csv --label subtype
    python feature_importance_explorer.py --input expression.tsv --label subtype \
        --sample-col sample_id --top-n 25 --out-prefix results/subtype

Requirements:
    pip install pandas numpy scikit-learn xgboost matplotlib
"""

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_squared_error

try:
    import xgboost as xgb
except ImportError:
    sys.exit(
        "xgboost is required but not installed.\n"
        "Install it with: pip install xgboost"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an XGBoost model on gene expression data and "
                    "explore feature (gene) importances."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV/TSV expression matrix.")
    parser.add_argument("--label", required=True, help="Name of the column to predict (e.g. subtype, condition).")
    parser.add_argument("--sample-col", default=None, help="Name of a sample-ID column to exclude from features, if present.")
    parser.add_argument("--task", choices=["auto", "classification", "regression"], default="auto",
                         help="Prediction task type. 'auto' infers from the label column dtype/cardinality.")
    parser.add_argument("--top-n", type=int, default=20, help="Number of top important genes to report/plot (default: 20).")
    parser.add_argument("--test-size", type=float, default=0.25, help="Fraction of samples held out for testing (default: 0.25).")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--n-estimators", type=int, default=300, help="Number of XGBoost trees (default: 300).")
    parser.add_argument("--max-depth", type=int, default=4, help="Max tree depth (default: 4).")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="XGBoost learning rate (default: 0.05).")
    parser.add_argument("--importance-type", default="gain",
                         choices=["gain", "weight", "cover", "total_gain", "total_cover"],
                         help="XGBoost importance metric (default: gain).")
    parser.add_argument("--out-prefix", default="feature_importance",
                         help="Prefix for output files (default: 'feature_importance').")
    return parser.parse_args()


def load_data(path):
    sep = "\t" if path.lower().endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(path, sep=sep)
    if df.shape[1] < 2:
        sys.exit("Input file must have at least two columns (features + label).")
    return df


def infer_task(y):
    if y.dtype == object or str(y.dtype).startswith("category"):
        return "classification"
    n_unique = y.nunique()
    if n_unique <= max(10, int(0.05 * len(y))):
        return "classification"
    return "regression"


def main():
    args = parse_args()

    df = load_data(args.input)

    if args.label not in df.columns:
        sys.exit(f"Label column '{args.label}' not found in input. Available columns: {list(df.columns)}")

    drop_cols = [args.label]
    if args.sample_col:
        if args.sample_col not in df.columns:
            sys.exit(f"Sample column '{args.sample_col}' not found in input.")
        drop_cols.append(args.sample_col)

    y_raw = df[args.label]
    X = df.drop(columns=drop_cols)

    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        sys.exit(
            f"Non-numeric feature columns found: {non_numeric}. "
            "This tool expects a numeric gene-expression matrix; drop or "
            "encode these columns first (consider passing them as --sample-col "
            "if it's just a sample identifier)."
        )

    if X.isna().any().any():
        n_missing = int(X.isna().sum().sum())
        print(f"Note: filling {n_missing} missing expression values with per-gene median.")
        X = X.fillna(X.median(numeric_only=True))

    gene_names = X.columns.tolist()

    task = args.task
    if task == "auto":
        task = infer_task(y_raw)
    print(f"Task detected: {task}")

    label_encoder = None
    if task == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
        n_classes = len(label_encoder.classes_)
    else:
        y = y_raw.astype(float).values
        n_classes = None

    stratify = y if task == "classification" and n_classes > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=stratify
    )

    if task == "classification":
        objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
        model_kwargs = dict(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            objective=objective,
            eval_metric="logloss",
            random_state=args.random_state,
            importance_type=args.importance_type,
        )
        if n_classes > 2:
            model_kwargs["num_class"] = n_classes
        model = xgb.XGBClassifier(**model_kwargs)
    else:
        model = xgb.XGBRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            objective="reg:squarederror",
            random_state=args.random_state,
            importance_type=args.importance_type,
        )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\n--- Model performance (held-out test set) ---")
    if task == "classification":
        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")
        target_names = [str(c) for c in label_encoder.classes_]
        print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
    else:
        r2 = r2_score(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred) ** 0.5
        print(f"R^2: {r2:.4f}")
        print(f"RMSE: {rmse:.4f}")

    importances = model.feature_importances_

    importance_df = pd.DataFrame({"gene": gene_names, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=False).reset_index(drop=True)

    csv_path = f"{args.out_prefix}_importances.csv"
    importance_df.to_csv(csv_path, index=False)
    print(f"\nSaved full gene importance ranking to: {csv_path}")

    top_df = importance_df.head(args.top_n)
    print(f"\nTop {len(top_df)} genes by {args.importance_type}:")
    for _, row in top_df.iterrows():
        print(f"  {row['gene']:<25} {row['importance']:.4f}")

    fig_height = max(4, 0.35 * len(top_df))
    fig, ax = plt.subplots(figsize=(8, fig_height))
    ax.barh(top_df["gene"][::-1], top_df["importance"][::-1], color="#2b6cb0")
    ax.set_xlabel(f"Importance ({args.importance_type})")
    ax.set_title(f"Top {len(top_df)} important genes (XGBoost, predicting '{args.label}')")
    fig.tight_layout()

    png_path = f"{args.out_prefix}_top_genes.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved top-genes bar chart to: {png_path}")


if __name__ == "__main__":
    main()
