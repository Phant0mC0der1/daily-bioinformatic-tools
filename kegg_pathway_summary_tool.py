#!/usr/bin/env python3
"""
KEGG Pathway Summary Tool
=========================

Summarises enriched pathways from a pathway enrichment results file
(e.g. output from KEGG enrichment analysis via clusterProfiler, gseapy,
DAVID, Enrichr, etc.).

Input:
    A CSV/TSV file containing at least these columns (flexible naming,
    matched case-insensitively against common synonyms):
        - pathway / term / description   : pathway name
        - p-value / pvalue / p.adjust / padj / fdr : significance
        - gene count / count / genes     : number of genes in the pathway
        - fold enrichment / enrichment / odds ratio (optional)

Output:
    - A filtered/sorted summary table (CSV)
    - A horizontal bar chart of the top-N most significant pathways
      ranked by -log10(p-value), saved as PNG

Usage:
    python kegg_pathway_summary_tool.py --input enrichment.csv --top 20 \
        --pvalue-cutoff 0.05 --output-prefix kegg_summary

    # Read from stdin, write to default prefix "kegg_summary"
    cat enrichment.csv | python kegg_pathway_summary_tool.py --input -
"""

import argparse
import sys
import csv
import math
import io


PATHWAY_COL_CANDIDATES = [
    "pathway", "term", "description", "pathway_name", "name", "kegg_pathway"
]
PVALUE_COL_CANDIDATES = [
    "p.adjust", "padj", "adj_pvalue", "adjusted p-value", "fdr", "qvalue",
    "q-value", "pvalue", "p-value", "p_value", "pval"
]
COUNT_COL_CANDIDATES = [
    "count", "gene count", "gene_count", "genes", "hits", "overlap"
]
ENRICHMENT_COL_CANDIDATES = [
    "fold enrichment", "foldenrichment", "enrichment", "odds ratio",
    "oddsratio", "enrichmentscore", "combined score", "combinedscore"
]


def normalize(s):
    return s.strip().lower().replace("_", " ").replace(".", " ").replace("-", " ")


def find_column(fieldnames, candidates):
    normalized_map = {normalize(f): f for f in fieldnames}
    for cand in candidates:
        norm_cand = normalize(cand)
        if norm_cand in normalized_map:
            return normalized_map[norm_cand]
    # fallback: substring match
    for f in fieldnames:
        nf = normalize(f)
        for cand in candidates:
            if normalize(cand) in nf:
                return f
    return None


def sniff_delimiter(sample):
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        return dialect.delimiter
    except csv.Error:
        return ","


def load_rows(path):
    if path == "-":
        text = sys.stdin.read()
    else:
        with open(path, "r", newline="") as fh:
            text = fh.read()

    if not text.strip():
        raise ValueError("Input file is empty.")

    delimiter = sniff_delimiter(text[:4096])
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("Could not detect header row / columns in input.")

    rows = [row for row in reader]
    if not rows:
        raise ValueError("No data rows found in input.")

    return reader.fieldnames, rows


def to_float(value, default=None):
    if value is None:
        return default
    value = str(value).strip()
    if value == "" or value.lower() in ("na", "nan", "n/a"):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def summarize(fieldnames, rows, pvalue_cutoff, top_n):
    pathway_col = find_column(fieldnames, PATHWAY_COL_CANDIDATES)
    pvalue_col = find_column(fieldnames, PVALUE_COL_CANDIDATES)
    count_col = find_column(fieldnames, COUNT_COL_CANDIDATES)
    enrichment_col = find_column(fieldnames, ENRICHMENT_COL_CANDIDATES)

    if pathway_col is None:
        raise ValueError(
            f"Could not find a pathway/term name column. Available columns: {fieldnames}"
        )
    if pvalue_col is None:
        raise ValueError(
            f"Could not find a p-value/adjusted p-value column. Available columns: {fieldnames}"
        )

    records = []
    for row in rows:
        pathway = (row.get(pathway_col) or "").strip()
        if not pathway:
            continue
        pval = to_float(row.get(pvalue_col))
        if pval is None or pval <= 0:
            continue
        count = to_float(row.get(count_col)) if count_col else None
        enrichment = to_float(row.get(enrichment_col)) if enrichment_col else None

        neg_log10_p = -math.log10(pval) if pval > 0 else float("inf")

        records.append({
            "pathway": pathway,
            "pvalue": pval,
            "neg_log10_pvalue": neg_log10_p,
            "gene_count": count,
            "fold_enrichment": enrichment,
        })

    significant = [r for r in records if r["pvalue"] <= pvalue_cutoff]
    significant.sort(key=lambda r: r["pvalue"])

    top = significant[:top_n] if top_n else significant

    return {
        "pathway_col": pathway_col,
        "pvalue_col": pvalue_col,
        "count_col": count_col,
        "enrichment_col": enrichment_col,
        "total_pathways": len(records),
        "significant_pathways": len(significant),
        "top": top,
        "all_significant": significant,
    }


def write_summary_csv(path, records):
    fieldnames = ["pathway", "pvalue", "neg_log10_pvalue", "gene_count", "fold_enrichment"]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def write_bar_chart(path, records, title="Top Enriched KEGG Pathways"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "matplotlib is not installed; skipping chart generation. "
            "Install with: pip install matplotlib",
            file=sys.stderr,
        )
        return False

    if not records:
        print("No significant pathways to plot; skipping chart.", file=sys.stderr)
        return False

    ordered = list(reversed(records))
    labels = [r["pathway"] for r in ordered]
    values = [r["neg_log10_pvalue"] for r in ordered]

    height = max(3, 0.4 * len(labels) + 1)
    fig, ax = plt.subplots(figsize=(10, height))
    bars = ax.barh(labels, values, color="#3B82C4")

    if any(r["gene_count"] is not None for r in ordered):
        for bar, r in zip(bars, ordered):
            if r["gene_count"] is not None:
                ax.text(
                    bar.get_width(),
                    bar.get_y() + bar.get_height() / 2,
                    f"  n={int(r['gene_count'])}",
                    va="center",
                    fontsize=8,
                )

    ax.set_xlabel("-log10(p-value)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Summarise enriched KEGG (or other) pathway results into a table and bar chart."
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to pathway enrichment CSV/TSV file (use '-' for stdin)."
    )
    parser.add_argument(
        "--pvalue-cutoff", type=float, default=0.05,
        help="Significance cutoff on the p-value/adjusted p-value column (default: 0.05)."
    )
    parser.add_argument(
        "--top", type=int, default=20,
        help="Number of top pathways to include in the chart/report (default: 20; 0 = all significant)."
    )
    parser.add_argument(
        "--output-prefix", default="kegg_summary",
        help="Prefix for output files (default: kegg_summary -> kegg_summary.csv, kegg_summary.png)."
    )
    args = parser.parse_args()

    try:
        fieldnames, rows = load_rows(args.input)
        result = summarize(fieldnames, rows, args.pvalue_cutoff, args.top)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    csv_path = f"{args.output_prefix}.csv"
    png_path = f"{args.output_prefix}.png"

    write_summary_csv(csv_path, result["all_significant"])
    chart_written = write_bar_chart(png_path, result["top"])

    print(f"Detected columns -> pathway: '{result['pathway_col']}', "
          f"p-value: '{result['pvalue_col']}', "
          f"gene count: '{result['count_col']}', "
          f"fold enrichment: '{result['enrichment_col']}'")
    print(f"Total pathways parsed: {result['total_pathways']}")
    print(f"Significant pathways (p <= {args.pvalue_cutoff}): {result['significant_pathways']}")
    print(f"Summary table written to: {csv_path}")
    if chart_written:
        print(f"Bar chart written to: {png_path}")

    print("\nTop pathways:")
    for r in result["top"]:
        count_str = f", genes={int(r['gene_count'])}" if r["gene_count"] is not None else ""
        print(f"  {r['pathway']}: p={r['pvalue']:.3g}{count_str}")


if __name__ == "__main__":
    main()
