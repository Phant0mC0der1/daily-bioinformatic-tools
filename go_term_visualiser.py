#!/usr/bin/env python3
"""
GO Term Visualiser

Reads a GO enrichment results CSV and produces:
  1. A bar chart of the top enriched GO terms (ranked by significance).
  2. A bubble plot of GO terms (fold enrichment vs -log10(p-value),
     bubble size = gene count).

Expected input columns (case-insensitive, flexible naming):
  - GO term id/name : one of "go_id", "go_term", "term", "name", "description"
  - p-value          : one of "p_value", "pvalue", "p.adjust", "padj", "fdr", "qvalue"
  - fold enrichment  : one of "fold_enrichment", "enrichment", "fold_change", "odds_ratio"
  - gene count       : one of "gene_count", "count", "n_genes", "genes"

Usage:
    python go_term_visualiser.py enrichment.csv
    python go_term_visualiser.py enrichment.csv --top 15 --outdir plots/
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TERM_CANDIDATES = ["go_term", "term", "name", "description", "go_name", "go_id"]
PVALUE_CANDIDATES = ["p_value", "pvalue", "p.adjust", "padj", "fdr", "qvalue", "q_value"]
FOLD_CANDIDATES = ["fold_enrichment", "enrichment", "fold_change", "odds_ratio", "enrichment_score"]
COUNT_CANDIDATES = ["gene_count", "count", "n_genes", "genes", "gene_number", "hits"]


def find_column(df, candidates, required=True, label=""):
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    if required:
        raise ValueError(
            f"Could not find a column for {label}. Looked for any of: {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def load_enrichment(csv_path):
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"{csv_path} contains no rows.")

    term_col = find_column(df, TERM_CANDIDATES, label="GO term name")
    pval_col = find_column(df, PVALUE_CANDIDATES, label="p-value")
    fold_col = find_column(df, FOLD_CANDIDATES, required=False, label="fold enrichment")
    count_col = find_column(df, COUNT_CANDIDATES, required=False, label="gene count")

    df = df.copy()
    df["_term"] = df[term_col].astype(str)
    df["_pvalue"] = pd.to_numeric(df[pval_col], errors="coerce")
    df = df.dropna(subset=["_pvalue"])
    df = df[df["_pvalue"] > 0]

    df["_neg_log10_p"] = -np.log10(df["_pvalue"])
    df["_fold"] = pd.to_numeric(df[fold_col], errors="coerce") if fold_col else df["_neg_log10_p"]
    df["_count"] = pd.to_numeric(df[count_col], errors="coerce") if count_col else 20.0
    df["_count"] = df["_count"].fillna(df["_count"].median() if df["_count"].notna().any() else 20.0)

    return df.sort_values("_pvalue")


def make_bar_chart(df, top_n, out_path):
    top = df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(top))))
    ax.barh(top["_term"], top["_neg_log10_p"], color="#3B7DD8")
    ax.set_xlabel("-log10(p-value)")
    ax.set_title(f"Top {len(top)} Enriched GO Terms")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_bubble_plot(df, top_n, out_path):
    top = df.head(top_n)
    sizes = 30 + 400 * (top["_count"] - top["_count"].min()) / max(
        1e-9, (top["_count"].max() - top["_count"].min())
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(
        top["_fold"], top["_neg_log10_p"], s=sizes, c=top["_neg_log10_p"],
        cmap="viridis", alpha=0.75, edgecolors="black", linewidths=0.5,
    )
    for _, row in top.iterrows():
        ax.annotate(row["_term"], (row["_fold"], row["_neg_log10_p"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Fold Enrichment")
    ax.set_ylabel("-log10(p-value)")
    ax.set_title(f"GO Term Bubble Plot (top {len(top)}, size = gene count)")
    fig.colorbar(scatter, ax=ax, label="-log10(p-value)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualise GO term enrichment results.")
    parser.add_argument("csv", help="Path to GO enrichment CSV file.")
    parser.add_argument("--top", type=int, default=20, help="Number of top terms to plot (default: 20).")
    parser.add_argument("--outdir", default=".", help="Directory to write plots into (default: current dir).")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"Error: file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_enrichment(csv_path)

    bar_path = outdir / f"{csv_path.stem}_bar_chart.png"
    bubble_path = outdir / f"{csv_path.stem}_bubble_plot.png"

    make_bar_chart(df, args.top, bar_path)
    make_bubble_plot(df, args.top, bubble_path)

    print(f"Loaded {len(df)} GO terms from {csv_path}")
    print(f"Bar chart saved to:    {bar_path}")
    print(f"Bubble plot saved to:  {bubble_path}")


if __name__ == "__main__":
    main()
