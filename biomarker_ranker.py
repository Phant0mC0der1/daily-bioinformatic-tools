#!/usr/bin/env python3
"""
Biomarker Ranker

Ranks candidate biomarker genes using a composite score built from
fold change, statistical significance (p-value), and expression level.

Input: a CSV/TSV with (at minimum) columns identifying the gene, fold
change, p-value, and expression level. Column names are matched
case-insensitively against a set of common aliases.

Output:
- A ranked CSV of all genes with their composite biomarker score.
- A horizontal bar chart (PNG) of the top-N ranked genes.

Usage:
    python biomarker_ranker.py -i genes.csv -o ranked_biomarkers.csv --plot ranked_biomarkers.png --top 20
"""

import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLUMN_ALIASES = {
    "gene": ["gene", "gene_id", "gene_name", "symbol", "genes"],
    "fold_change": ["fold_change", "foldchange", "fc", "log2fc", "log2foldchange", "log2_fold_change"],
    "p_value": ["p_value", "pvalue", "pval", "p.value", "padj", "adj_p_value", "adjusted_p_value", "fdr"],
    "expression": ["expression", "expr", "mean_expression", "avg_expression", "baseexpression", "basemean"],
}


def find_column(columns, aliases):
    lowered = {c.lower().strip(): c for c in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def load_table(path):
    sep = "\t" if path.lower().endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(path, sep=sep)

    resolved = {}
    for key, aliases in COLUMN_ALIASES.items():
        col = find_column(df.columns, aliases)
        if col is None:
            raise ValueError(
                f"Could not find a column for '{key}'. Expected one of: {aliases}. "
                f"Found columns: {list(df.columns)}"
            )
        resolved[key] = col

    out = df.rename(columns={v: k for k, v in resolved.items()})[list(resolved.keys())]
    out = out.dropna(subset=["gene"])
    for col in ("fold_change", "p_value", "expression"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["fold_change", "p_value", "expression"])
    return out


def is_log2_scale(fold_change_values):
    # Heuristic: log2FC values are typically small and span negative/positive;
    # raw fold-change values are typically all positive and often >> 2.
    return (fold_change_values < 0).any()


def compute_score(df, p_value_floor=1e-300):
    df = df.copy()

    log2fc = df["fold_change"] if is_log2_scale(df["fold_change"]) else np.log2(df["fold_change"].clip(lower=1e-9))
    df["log2_fold_change"] = log2fc

    p = df["p_value"].clip(lower=p_value_floor, upper=1.0)
    neg_log10_p = -np.log10(p)

    expr = df["expression"].clip(lower=0)
    log_expr = np.log2(expr + 1)

    def zscore(s):
        std = s.std(ddof=0)
        if std == 0 or np.isnan(std):
            return pd.Series(np.zeros(len(s)), index=s.index)
        return (s - s.mean()) / std

    df["score_fold_change"] = zscore(log2fc.abs())
    df["score_significance"] = zscore(neg_log10_p)
    df["score_expression"] = zscore(log_expr)

    df["biomarker_score"] = (
        df["score_fold_change"] + df["score_significance"] + df["score_expression"]
    )
    return df


def main():
    parser = argparse.ArgumentParser(description="Rank candidate biomarker genes by fold change, p-value, and expression.")
    parser.add_argument("-i", "--input", required=True, help="Input CSV/TSV with gene, fold change, p-value, expression columns.")
    parser.add_argument("-o", "--output", default="ranked_biomarkers.csv", help="Output CSV path for ranked results.")
    parser.add_argument("--plot", default=None, help="Optional output path for a top-N bar chart PNG.")
    parser.add_argument("--top", type=int, default=20, help="Number of top genes to plot (default: 20).")
    args = parser.parse_args()

    try:
        df = load_table(args.input)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if df.empty:
        print("Error: no usable rows after parsing/cleaning input.", file=sys.stderr)
        sys.exit(1)

    scored = compute_score(df)
    ranked = scored.sort_values("biomarker_score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))

    ranked.to_csv(args.output, index=False)
    print(f"Wrote ranked biomarkers for {len(ranked)} genes to {args.output}")

    if args.plot:
        top = ranked.head(args.top).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(top))))
        colors = ["#d62728" if v >= 0 else "#1f77b4" for v in top["log2_fold_change"]]
        ax.barh(top["gene"], top["biomarker_score"], color=colors)
        ax.set_xlabel("Composite biomarker score")
        ax.set_title(f"Top {len(top)} candidate biomarkers")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Wrote plot to {args.plot}")


if __name__ == "__main__":
    main()
