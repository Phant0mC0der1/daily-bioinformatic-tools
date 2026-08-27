#!/usr/bin/env python3
"""
Primer Checker

Calculates melting temperature (Tm), GC content, length, and flags basic
hairpin (self-complementary) structures for one or more DNA primers.

Usage:
    python primer_checker.py --seq ACGTACGTACGTACGT
    python primer_checker.py --seq ACGTACGT --seq GGCCTTAA
    python primer_checker.py --fasta primers.fasta
    cat primers.fasta | python primer_checker.py
    python primer_checker.py --seq ACGTACGTACGTACGT --csv results.csv
"""

import argparse
import csv
import sys

VALID_BASES = set("ACGTacgt")
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def read_fasta(handle):
    name = None
    seq_chunks = []
    for line in handle:
        line = line.rstrip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                yield name, "".join(seq_chunks)
            name = line[1:].strip() or "unnamed"
            seq_chunks = []
        else:
            seq_chunks.append(line)
    if name is not None:
        yield name, "".join(seq_chunks)


def gc_content(seq):
    seq = seq.upper()
    if not seq:
        return 0.0
    gc = sum(1 for base in seq if base in "GC")
    return 100.0 * gc / len(seq)


def melting_temp(seq):
    """Wallace rule for short primers (<14 nt); GC formula for longer ones."""
    seq = seq.upper()
    length = len(seq)
    if length == 0:
        return 0.0
    a = seq.count("A")
    t = seq.count("T")
    g = seq.count("G")
    c = seq.count("C")
    if length < 14:
        return 2 * (a + t) + 4 * (g + c)
    return 64.9 + 41 * (g + c - 16.4) / length


def reverse_complement(seq):
    seq = seq.upper()
    return "".join(COMPLEMENT.get(base, "N") for base in reversed(seq))


def find_hairpins(seq, min_stem=4, min_loop=3):
    """Basic self-complementarity scan: looks for a subsequence near the
    end of the primer whose reverse complement appears earlier, separated
    by at least min_loop bases (a candidate hairpin loop)."""
    seq = seq.upper()
    n = len(seq)
    hairpins = []
    for stem_len in range(min_stem, n // 2 + 1):
        for i in range(0, n - stem_len + 1):
            arm1 = seq[i:i + stem_len]
            search_start = i + stem_len + min_loop
            for j in range(search_start, n - stem_len + 1):
                arm2 = seq[j:j + stem_len]
                if arm2 == reverse_complement(arm1):
                    hairpins.append({
                        "stem_length": stem_len,
                        "arm1_pos": (i, i + stem_len),
                        "arm2_pos": (j, j + stem_len),
                        "loop_length": j - (i + stem_len),
                    })
    return hairpins


def invalid_bases(seq):
    return sorted({base for base in seq if base.upper() not in "ACGT"})


def check_primer(name, seq):
    result = {
        "name": name,
        "sequence": seq.upper(),
        "length": len(seq),
        "gc_percent": round(gc_content(seq), 2),
        "tm_celsius": round(melting_temp(seq), 2),
    }
    bad_bases = invalid_bases(seq)
    if bad_bases:
        result["warning"] = f"non-ACGT characters found: {', '.join(bad_bases)}"
        result["hairpins"] = []
        return result

    hairpins = find_hairpins(seq)
    result["hairpins"] = hairpins
    result["hairpin_count"] = len(hairpins)
    return result


def print_report(result):
    print(f"Primer: {result['name']}")
    print(f"  Sequence     : {result['sequence']}")
    print(f"  Length       : {result['length']} nt")
    print(f"  GC content   : {result['gc_percent']}%")
    print(f"  Melting temp : {result['tm_celsius']} C")
    if result.get("warning"):
        print(f"  Warning      : {result['warning']}")
    else:
        count = result["hairpin_count"]
        print(f"  Hairpins     : {count} candidate(s) found")
        for h in result["hairpins"]:
            print(
                f"    - stem={h['stem_length']}nt "
                f"arm1={h['arm1_pos']} arm2={h['arm2_pos']} "
                f"loop={h['loop_length']}nt"
            )
    print()


def write_csv(results, path):
    fieldnames = ["name", "sequence", "length", "gc_percent", "tm_celsius",
                  "hairpin_count", "warning"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "name": r["name"],
                "sequence": r["sequence"],
                "length": r["length"],
                "gc_percent": r["gc_percent"],
                "tm_celsius": r["tm_celsius"],
                "hairpin_count": r.get("hairpin_count", ""),
                "warning": r.get("warning", ""),
            })
    print(f"Results written to {path}")


def main():
    parser = argparse.ArgumentParser(description="Check primer Tm, GC%, length, and basic hairpins.")
    parser.add_argument("--seq", action="append", default=[], help="Primer sequence (repeatable).")
    parser.add_argument("--fasta", help="FASTA file of primers.")
    parser.add_argument("--csv", help="Optional path to write results as CSV.")
    args = parser.parse_args()

    primers = []
    for i, seq in enumerate(args.seq, start=1):
        primers.append((f"primer_{i}", seq))

    if args.fasta:
        with open(args.fasta) as f:
            primers.extend(read_fasta(f))
    elif not args.seq and not sys.stdin.isatty():
        primers.extend(read_fasta(sys.stdin))

    if not primers:
        parser.error("No primers provided. Use --seq, --fasta, or pipe FASTA via stdin.")

    results = [check_primer(name, seq) for name, seq in primers]

    for result in results:
        print_report(result)

    if args.csv:
        write_csv(results, args.csv)


if __name__ == "__main__":
    main()
