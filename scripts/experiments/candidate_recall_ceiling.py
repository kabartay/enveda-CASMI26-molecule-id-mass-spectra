"""How many training structures could an external candidate pool (COCONUT) propose at all?

For each training library: the share of its structures whose key is in COCONUT, overall and for the
structures with no spectra in any other library (the class-2 situation). Also the number of COCONUT
structures within the ppm window of each such structure's mass, which says how hard the ranking is.

Keys: COCONUT's own ``standard_inchi_key`` first block against the training metric key. The two differ
for tautomers and salts, so the shares are a proxy (the metric key differs from an InChIKey first block
for 1.6% of training SMILES); the proper metric keys of COCONUT come with the retrieval change.

With ``--metric-keys`` the COCONUT side uses the metric keys of ``build-coconut-cache`` instead.

Usage: .venv/bin/python scripts/experiments/candidate_recall_ceiling.py [--coconut PATH] [--ppm 10] [--metric-keys]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.adapters.library_index import LibraryIndex
from casmi.interfaces.cli import COCONUT_CACHE, LIBRARY_INDEX, cache_dir

DEFAULT_COCONUT = Path("data/external/coconut/coconut_csv_lite-11-2026.csv")


def coconut_table(path: Path) -> pl.DataFrame:
    """COCONUT keys and neutral masses: one row per distinct InChIKey first block."""
    return (
        pl.scan_csv(path, infer_schema_length=10000)
        .select(
            pl.col("standard_inchi_key").str.slice(0, 14).alias("ik14"),
            pl.col("exact_molecular_weight").alias("mass"),
        )
        .drop_nulls()
        .unique("ik14")
        .collect()
    )


def coconut_metric_keys() -> pl.DataFrame:
    """COCONUT metric keys and masses from the cache written by ``build-coconut-cache``."""
    return pl.read_parquet(cache_dir() / COCONUT_CACHE, columns=["key", "monoisotopic_mass"]).rename(
        {"key": "ik14", "monoisotopic_mass": "mass"}
    )


def libraries_per_structure(index: LibraryIndex) -> list[set[str]]:
    """For each indexed structure, the libraries that hold at least one of its spectra."""
    libs: list[set[str]] = [set() for _ in range(len(index.keys))]
    for sid, lib in zip(index.spec_structure.tolist(), index.spec_library.tolist(), strict=True):
        libs[sid].add(index.libraries[lib])
    return libs


def main() -> None:
    """Print, per library, the COCONUT coverage of its structures and the size of the mass window."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--coconut", type=Path, default=DEFAULT_COCONUT)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--metric-keys", action="store_true", help="use the COCONUT cache's metric keys")
    args = parser.parse_args()

    coconut = coconut_metric_keys() if args.metric_keys else coconut_table(args.coconut)
    in_coconut = set(coconut["ik14"].to_list())
    masses = np.sort(coconut["mass"].to_numpy())
    print(f"COCONUT: {coconut.height} distinct {'metric keys' if args.metric_keys else 'InChIKey first blocks'}")

    index = LibraryIndex.load(cache_dir() / LIBRARY_INDEX)
    libs = libraries_per_structure(index)
    train_keys = set(index.keys)
    print(f"training structures: {len(train_keys)}; also in COCONUT: {len(train_keys & in_coconut)}")
    print(f"COCONUT structures not in training: {len(in_coconut - train_keys)}\n")

    by_lib: dict[str, list[int]] = defaultdict(list)
    for sid, owned in enumerate(libs):
        for lib in owned:
            by_lib[lib].append(sid)

    print(
        f"{'library':<28}{'structures':>11}{'in COCONUT':>12}{'only here':>11}{'only, in COCONUT':>18}"
        f"{'window median':>15}"
    )
    for lib, sids in sorted(by_lib.items(), key=lambda kv: -len(kv[1])):
        keys = [index.keys[s] for s in sids]
        hit = np.mean([k in in_coconut for k in keys])
        only = [s for s in sids if libs[s] == {lib}]
        only_hit = np.mean([index.keys[s] in in_coconut for s in only]) if only else float("nan")
        mass = index.structure_mass[only] if only else np.array([])
        mass = mass[np.isfinite(mass)]
        half = mass * args.ppm * 1e-6
        window = np.searchsorted(masses, mass + half) - np.searchsorted(masses, mass - half)
        median = float(np.median(window)) if window.size else float("nan")
        print(f"{lib:<28}{len(sids):>11}{hit:>12.3f}{len(only):>11}{only_hit:>18.3f}{median:>15.0f}")


if __name__ == "__main__":
    main()
