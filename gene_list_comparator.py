#!/usr/bin/env python3
"""
Gene List Comparator

Compares two gene lists and reports:
- Genes unique to each list
- Genes shared between both lists
- Set statistics (Jaccard index, overlap coefficient)
- A two-circle Venn diagram (drawn with plain matplotlib, no
  matplotlib-venn dependency required)

Usage:
    python gene_list_comparator.py listA.txt listB.txt
    python gene_list_comparator.py listA.txt listB.txt \
        --labels "Tumor" "Normal" --out-prefix results/comparison

Input files:
    Plain text files with one gene symbol per line (CSV/TSV lines are
    also accepted; only the first column is used). Blank lines and
    lines starting with '#' are ignored. Matching is case-insensitive;
    output preserves the casing of each gene's first occurrence.

Outputs (written next to --out-prefix, default "gene_list_comparison"):
    <out-prefix>_overlap.csv   long-format table: gene, in_list_a, in_list_b, membership
    <out-prefix>_summary.txt   human-readable summary statistics
    <out-prefix>_venn.png      two-circle Venn diagram
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_gene_list(path):
    """Read one gene symbol per line into {UPPERCASE: original_casing}."""
    genes = {}
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for sep in ("\t", ","):
                if sep in line:
                    line = line.split(sep)[0].strip()
                    break
            else:
                line = line.split()[0] if " " in line else line
            if not line:
                continue
            key = line.upper()
            if key not in genes:
                genes[key] = line
    return genes


def compare(genes_a, genes_b):
    set_a, set_b = set(genes_a), set(genes_b)
    shared = set_a & set_b
    only_a = set_a - set_b
    only_b = set_b - set_a
    union = set_a | set_b
    jaccard = len(shared) / len(union) if union else 0.0
    overlap_coeff = len(shared) / min(len(set_a), len(set_b)) if set_a and set_b else 0.0
    return {
        "shared": shared,
        "only_a": only_a,
        "only_b": only_b,
        "union": union,
        "jaccard": jaccard,
        "overlap_coeff": overlap_coeff,
    }


def write_csv(path, genes_a, genes_b, result):
    rows = []
    for key in sorted(result["union"]):
        in_a = key in genes_a
        in_b = key in genes_b
        membership = "both" if (in_a and in_b) else ("A_only" if in_a else "B_only")
        display = genes_a.get(key) or genes_b.get(key)
        rows.append((display, in_a, in_b, membership))

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["gene", "in_list_a", "in_list_b", "membership"])
        writer.writerows(rows)


def write_summary(path, genes_a, genes_b, result, label_a, label_b):
    shared_names = sorted(genes_a.get(k) or genes_b.get(k) for k in result["shared"])
    lines = [
        "Gene List Comparator - Summary",
        "=" * 32,
        f"List A ({label_a}): {len(genes_a)} genes",
        f"List B ({label_b}): {len(genes_b)} genes",
        f"Union: {len(result['union'])} genes",
        f"Shared (intersection): {len(result['shared'])} genes",
        f"Only in {label_a}: {len(result['only_a'])} genes",
        f"Only in {label_b}: {len(result['only_b'])} genes",
        f"Jaccard index: {result['jaccard']:.4f}",
        f"Overlap coefficient: {result['overlap_coeff']:.4f}",
        "",
        "Shared genes: " + (", ".join(shared_names) if shared_names else "(none)"),
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def draw_venn(path, result, label_a, label_b):
    only_a = len(result["only_a"])
    only_b = len(result["only_b"])
    shared = len(result["shared"])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")

    circle_a = plt.Circle((4, 4), 3, alpha=0.5, color="#4C72B0")
    circle_b = plt.Circle((6, 4), 3, alpha=0.5, color="#DD8452")
    ax.add_patch(circle_a)
    ax.add_patch(circle_b)

    ax.text(2.3, 4, str(only_a), fontsize=16, ha="center", va="center")
    ax.text(7.7, 4, str(only_b), fontsize=16, ha="center", va="center")
    ax.text(5, 4, str(shared), fontsize=16, ha="center", va="center")

    ax.text(2.3, 7.4, label_a, fontsize=13, ha="center", va="center", color="#4C72B0")
    ax.text(7.7, 7.4, label_b, fontsize=13, ha="center", va="center", color="#DD8452")

    ax.set_title("Gene List Overlap")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Compare two gene lists: overlap, Venn diagram, statistics."
    )
    parser.add_argument("list_a", help="Path to first gene list (one gene per line)")
    parser.add_argument("list_b", help="Path to second gene list (one gene per line)")
    parser.add_argument(
        "--labels", nargs=2, metavar=("LABEL_A", "LABEL_B"), default=None,
        help="Labels for list A and list B (default: filenames)",
    )
    parser.add_argument(
        "--out-prefix", default="gene_list_comparison",
        help="Prefix for output files (default: gene_list_comparison)",
    )
    args = parser.parse_args()

    path_a, path_b = Path(args.list_a), Path(args.list_b)
    for p in (path_a, path_b):
        if not p.exists():
            sys.exit(f"Error: input file not found: {p}")

    label_a, label_b = args.labels if args.labels else (path_a.stem, path_b.stem)

    genes_a = read_gene_list(path_a)
    genes_b = read_gene_list(path_b)

    if not genes_a:
        sys.exit(f"Error: no genes found in {path_a}")
    if not genes_b:
        sys.exit(f"Error: no genes found in {path_b}")

    result = compare(genes_a, genes_b)

    out_prefix = Path(args.out_prefix)
    if out_prefix.parent != Path("."):
        out_prefix.parent.mkdir(parents=True, exist_ok=True)

    csv_path = f"{out_prefix}_overlap.csv"
    summary_path = f"{out_prefix}_summary.txt"
    venn_path = f"{out_prefix}_venn.png"

    write_csv(csv_path, genes_a, genes_b, result)
    write_summary(summary_path, genes_a, genes_b, result, label_a, label_b)
    draw_venn(venn_path, result, label_a, label_b)

    print(f"Compared {len(genes_a)} genes ({label_a}) vs {len(genes_b)} genes ({label_b})")
    print(
        f"Shared: {len(result['shared'])} | "
        f"Only {label_a}: {len(result['only_a'])} | "
        f"Only {label_b}: {len(result['only_b'])}"
    )
    print(f"Jaccard index: {result['jaccard']:.4f}")
    print(f"Wrote: {csv_path}, {summary_path}, {venn_path}")


if __name__ == "__main__":
    main()
