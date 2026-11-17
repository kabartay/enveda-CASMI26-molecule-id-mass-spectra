"""Merge feature dumps (and their runs) of different protocols into one mixed validation set.

Molecule ids get a prefix per input (``c1:``, ``d:``), so the same structure scored under class1 and
under disjoint counts as two molecules; folds are kept. The output run and dump feed ``train-ranker``.

Usage: .venv/bin/python scripts/experiments/merge_dumps.py OUT_NAME PREFIX:RUN.json:DUMP.parquet ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl


def main() -> None:
    """Write runs/OUT_NAME.json and runs/dump-OUT_NAME.parquet."""
    out_name, parts = sys.argv[1], sys.argv[2:]
    rr: dict[str, float] = {}
    folds: dict[str, int] = {}
    dumps = []
    base: dict = {}
    for part in parts:
        prefix, run_path, dump_path = part.split(":")
        run = json.loads(Path(run_path).read_text())
        base = base or run
        rr |= {f"{prefix}:{m}": v for m, v in run["rr"].items()}
        folds |= {f"{prefix}:{m}": f for m, f in run["folds"].items()}
        dump = pl.read_parquet(dump_path).with_columns((pl.lit(f"{prefix}:") + pl.col("molecule")).alias("molecule"))
        dumps.append(dump)
    merged = pl.concat(dumps, how="diagonal_relaxed")
    merged.write_parquet(Path("runs") / f"dump-{out_name}.parquet")
    record = {**base, "merged_from": parts, "rr": rr, "folds": folds, "mrr": float(np.mean(list(rr.values())))}
    Path("runs", f"{out_name}.json").write_text(json.dumps(record, indent=1))
    print(f"{len(rr)} molecules, {merged.height} rows, MRR {record['mrr']:.4f}")


if __name__ == "__main__":
    main()
