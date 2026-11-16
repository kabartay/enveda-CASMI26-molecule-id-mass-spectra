"""Command-line entry point and composition root: the only place adapters are wired into use cases.

Usage::

    .venv/bin/python -m casmi check-submission submissions/x.csv
    .venv/bin/python -m casmi predict --out submissions/smoke.csv          # no generators: fallback only
    .venv/bin/python -m casmi holdout-stats --fold 0 --library enveda-np-examples

``CASMI_DATA`` overrides the data directory (``data/raw`` locally, the dataset mount on Kaggle).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import polars as pl

from casmi.adapters import structure_cache
from casmi.adapters.parquet_spectra import ParquetQuerySource, ParquetReferenceSource
from casmi.adapters.structure_cache import StructureCache
from casmi.adapters.submission_csv import CsvSubmission, SubmissionError, read, validate
from casmi.application.evaluate import build_holdout
from casmi.application.identify import IdentifyMolecules

KEY_CACHE = "structure_keys.parquet"


def data_dir() -> Path:
    """Directory holding ``train.parquet``, ``test.parquet`` and ``sample_submission.csv``."""
    return Path(os.environ.get("CASMI_DATA", "data/raw"))


def cmd_check_submission(args: argparse.Namespace) -> int:
    """Validate a submission file against the test molecules."""
    test_ids = [q.molecule_id for q in ParquetQuerySource(args.test or data_dir() / "test.parquet").queries()]
    try:
        validate(read(args.path), test_ids)
    except SubmissionError as err:
        print(f"REJECTED: {err}")
        return 1
    print(f"OK: {len(test_ids)} molecules")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Run the identification pipeline on the test file and write a submission."""
    queries = ParquetQuerySource(data_dir() / "test.parquet").queries()
    pipeline = IdentifyMolecules(generators=[])  # generators are added by OpenSpec changes
    predictions = pipeline(queries)
    CsvSubmission(args.out, [q.molecule_id for q in queries]).write(predictions)
    print(f"wrote {args.out}: {len(predictions)} molecules")
    return 0


def cache_dir() -> Path:
    """Directory for derived caches (``CASMI_CACHE``, default ``data/cache``)."""
    return Path(os.environ.get("CASMI_CACHE", "data/cache"))


def load_structures() -> StructureCache | None:
    """The structure-key cache if it has been built, else ``None`` (with a warning)."""
    path = cache_dir() / KEY_CACHE
    if not path.exists():
        print(f"warning: {path} missing, using shipped inchikey14; run `python -m casmi build-key-cache`")
        return None
    return StructureCache.load(path)


def cmd_build_key_cache(args: argparse.Namespace) -> int:
    """Compute the metric key, formula and mass of every training SMILES once."""
    start = time.time()
    table = structure_cache.build(data_dir() / "train.parquet", cache_dir() / KEY_CACHE, args.workers)
    unparsed = table["key"].null_count()
    differs = table.filter(pl.col("key") != pl.col("shipped_ik14")).height
    print(
        f"{table.height} SMILES in {time.time() - start:.0f} s; {unparsed} without key; "
        f"{differs} with metric key != shipped inchikey14"
    )
    return 0


def cmd_holdout_stats(args: argparse.Namespace) -> int:
    """Count the held-out queries a fold yields (a quick check of the fold plumbing)."""
    refs = ParquetReferenceSource(
        data_dir() / "train.parquet", max_abs_ppm=args.max_ppm, structures=load_structures()
    ).references(libraries=args.library or None)
    holdout = build_holdout(refs, [args.fold])
    sizes = Counter(len(q.spectra) for q in holdout.queries)
    print(f"fold {args.fold}: {len(holdout.queries)} structures, {sum(k * v for k, v in sizes.items())} spectra")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to a command."""
    parser = argparse.ArgumentParser(prog="casmi")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check-submission", help="validate a submission CSV")
    p.add_argument("path")
    p.add_argument("--test", help="test parquet (default: $CASMI_DATA/test.parquet)")
    p.set_defaults(func=cmd_check_submission)

    p = sub.add_parser("predict", help="write a submission for the test file")
    p.add_argument("--out", default="submissions/submission.csv")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("build-key-cache", help="metric key, formula and mass of every training SMILES")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_build_key_cache)

    p = sub.add_parser("holdout-stats", help="size of a held-out fold")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--library", action="append", help="restrict to an ingest_lib (repeatable)")
    p.add_argument("--max-ppm", type=float, default=None)
    p.set_defaults(func=cmd_holdout_stats)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
