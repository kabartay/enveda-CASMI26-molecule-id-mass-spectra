"""How the shipped ``inchikey14`` relates to the metric key, over every training SMILES.

Needs ``data/cache/structure_keys.parquet`` (``python -m casmi build-key-cache``).

Usage: .venv/bin/python scripts/experiments/key_mismatch.py
"""

import polars as pl

from casmi.domain.folds import fold_of

t = pl.read_parquet("data/cache/structure_keys.parquet")
keyed = t.filter(pl.col("key").is_not_null())
print(f"SMILES {t.height:,}; without metric key {t['key'].null_count():,}")
print(f"metric key != shipped inchikey14: {keyed.filter(pl.col('key') != pl.col('shipped_ik14')).height:,} SMILES")
print(f"unique shipped keys {keyed['shipped_ik14'].n_unique():,}; unique metric keys {keyed['key'].n_unique():,}")

merged = keyed.group_by("key").agg(pl.col("shipped_ik14").n_unique().alias("n")).filter(pl.col("n") > 1)
print(
    f"metric keys covering >1 shipped key (tautomers the scorer merges): {merged.height:,}, "
    f"spanning {merged['n'].sum():,} shipped keys"
)
split = keyed.group_by("shipped_ik14").agg(pl.col("key").n_unique().alias("n")).filter(pl.col("n") > 1)
print(f"shipped keys split across >1 metric key: {split.height:,}")

pairs = keyed.select("shipped_ik14", "key").unique()
pairs = pairs.with_columns(
    pl.col("shipped_ik14").map_elements(fold_of, return_dtype=pl.Int64).alias("fold_shipped"),
    pl.col("key").map_elements(fold_of, return_dtype=pl.Int64).alias("fold_metric"),
)
leaky = pairs.group_by("key").agg(pl.col("fold_shipped").n_unique().alias("n")).filter(pl.col("n") > 1)
print(f"metric keys whose structures sat in >1 fold under shipped-key folds (leak): {leaky.height:,}")
moved = pairs.filter(pl.col("fold_shipped") != pl.col("fold_metric")).height
print(f"(shipped key, metric key) pairs that change fold: {moved:,} of {pairs.height:,}")
