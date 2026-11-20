"""Fingerprint-only MRR: the answer's rank among a dump's pool candidates ordered by ``fp_ll`` alone.

The measure reads only the fingerprint model's score, so no prior feature (popularity, COCONUT, annotation) can
lift it; it is the offline check for A5 models (``improve-fingerprint-model``). Library candidates are left out
(they come from training spectra, not from the pool). Ties take their best rank; beyond rank 25 counts 0.

Usage:
    scripts/experiments/fp_only_mrr.py runs/dump-mix-all-fp.parquet [--prefix d:]
"""

from __future__ import annotations

import argparse

import polars as pl

from casmi.domain.candidates import MAX_RANK


def fp_only_rr(dump: pl.DataFrame, prefix: str) -> pl.DataFrame:
    """Per-molecule reciprocal rank (column ``rr``) and fold of the molecules whose name starts with ``prefix``."""
    rows = dump.filter(pl.col("molecule").str.starts_with(prefix) & (pl.col("source") != "library"))
    ranked = rows.with_columns(pl.col("fp_ll").rank("min", descending=True).over("molecule").alias("_r"))
    hits = (
        ranked.filter(pl.col("label") & (pl.col("_r") <= MAX_RANK))
        .group_by("molecule")
        .agg((1.0 / pl.col("_r").min()).alias("rr"))
    )
    molecules = dump.filter(pl.col("molecule").str.starts_with(prefix)).group_by("molecule").agg(pl.col("fold").first())
    return molecules.join(hits, on="molecule", how="left").with_columns(pl.col("rr").fill_null(0.0))


def main() -> int:
    """Print the fingerprint-only MRR overall and per fold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump")
    parser.add_argument("--prefix", default="d:", help="molecule prefix of the disjoint queries ('' for all)")
    args = parser.parse_args()
    dump = pl.read_parquet(args.dump)
    if "fp_ll" not in dump.columns:
        raise SystemExit(f"{args.dump} has no fp_ll column (evaluate with --fp-models ... --fp-weight 0)")
    rr = fp_only_rr(dump, args.prefix)
    folds = rr.group_by("fold").agg(pl.col("rr").mean()).sort("fold")
    per_fold = " ".join(f"{f}:{v:.3f}" for f, v in folds.iter_rows())
    print(f"{args.dump}: fingerprint-only MRR {rr['rr'].mean():.4f} (n={rr.height}) | per fold {per_fold}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
