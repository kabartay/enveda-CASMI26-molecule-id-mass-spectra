"""First look at the competition data: schema and metadata counts, without loading peak arrays.

Usage: .venv/bin/python scripts/inspect_data.py
"""

import polars as pl
import pyarrow.parquet as pq

RAW = "data/raw"
META = [
    "ingest_lib",
    "adduct",
    "ionization_mode",
    "inchikey14",
    "precursor_mz",
    "collision_energy_orig_units",
    "num_peaks",
    "precursor_error_ppm",
    "base_peak_intensity",
]

for name in ("train", "test"):
    f = pq.ParquetFile(f"{RAW}/{name}.parquet")
    print(f"== {name}: {f.metadata.num_rows:,} rows, {f.metadata.num_row_groups} row groups")
    print(f.schema_arrow)

test = pl.read_parquet(f"{RAW}/test.parquet")
print("\n== test (visible copy; replaced by the hidden set at scoring)")
print(test.select(pl.len(), pl.col("molecule_id").n_unique().alias("molecules")))
print(test["adduct"].value_counts().sort("count", descending=True))
print(test.group_by("molecule_id").len()["len"].describe())

sub = pl.read_csv(f"{RAW}/sample_submission.csv")
print("\n== sample_submission", sub.shape, sub.head(2))

tr = pl.read_parquet(f"{RAW}/train.parquet", columns=META)
print("\n== train metadata, estimated size", round(tr.estimated_size("mb")), "MB")
print(
    tr.group_by("ingest_lib")
    .agg(pl.len(), pl.col("inchikey14").n_unique().alias("structures"))
    .sort("len", descending=True)
)
print("unique inchikey14:", tr["inchikey14"].n_unique())
print(tr["ionization_mode"].value_counts())
print("adducts:", tr["adduct"].n_unique(), "top:")
print(tr["adduct"].value_counts().sort("count", descending=True).head(15))
print(tr.select(pl.col("precursor_error_ppm").abs().quantile(q).alias(f"|ppm| q{q}") for q in (0.5, 0.9, 0.99)))
print(tr["num_peaks"].describe())
np_ = tr.filter(pl.col("ingest_lib") == "enveda-np-examples")
others = tr.filter(pl.col("ingest_lib") != "enveda-np-examples")["inchikey14"].unique()
print(
    "np-examples structures also in other libs:",
    np_["inchikey14"].unique().is_in(others.implode()).sum(),
    "/",
    np_["inchikey14"].n_unique(),
)
