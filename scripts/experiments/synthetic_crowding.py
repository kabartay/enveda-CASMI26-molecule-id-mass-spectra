"""How much of the pool's top-100 shortlist is synthetic enveda-180-only structures, and does dropping them help recall?

    .venv/bin/python scripts/experiments/synthetic_crowding.py [--max 250]

Queries: held-out np-examples (disjoint protocol: the answer's training spectra are hidden, as for a class-2 molecule).
Pool settings as shipped (7 ppm, offset 1.5, popularity 0.1, 100 kept). Reports the synthetic share of each shortlist
and the answer's recall in the shortlist with and without the synthetic-only structures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.adapters import pubchemlite
from casmi.adapters.library_index import LibraryIndex
from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.adapters.pool_retrieval import CandidatePool, PoolRetrievalConfig, PoolRetrievalGenerator, PriorWeights
from casmi.adapters.structure_cache import StructureCache
from casmi.application.evaluate import build_holdout
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.interfaces.cli import synthetic_only_keys


def main() -> None:
    """Print the synthetic share and recall@100 with and without synthetic-only structures."""
    p = argparse.ArgumentParser()
    p.add_argument("--max", type=int, default=250)
    args = p.parse_args()
    index = LibraryIndex.load("data/cache/library_index")
    pool = CandidatePool.build(
        pl.read_parquet("data/cache/coconut.parquet"), index, pubchemlite.load("data/cache/pubchemlite.parquet")
    )
    synthetic = synthetic_only_keys(index, pool)
    structures = StructureCache.load(Path("data/cache/structure_keys.parquet"))
    refs = ParquetReferenceSource(Path("data/raw/train.parquet"), max_abs_ppm=20.0, structures=structures).references(
        libraries=["enveda-np-examples"]
    )
    holdout = build_holdout(refs, [0, 1, 2, 3, 4], set(TEST_ADDUCTS), 1000.0, args.max)
    config = PoolRetrievalConfig(ppm=7.0, mass_offset_ppm=1.5, weights=PriorWeights(popularity=0.1))
    answers = {q.molecule_id for q in holdout.queries}
    base = PoolRetrievalGenerator(pool, config, answers)
    dropped = PoolRetrievalGenerator(pool, config, answers | synthetic)
    share, hit_base, hit_drop = [], 0, 0
    for q in holdout.queries:
        keys = [c.key for c in base.generate(q)]
        share.append(np.mean([k in synthetic for k in keys]) if keys else 0.0)
        hit_base += q.molecule_id in keys
        hit_drop += q.molecule_id in {c.key for c in dropped.generate(q)}
    n = len(holdout.queries)
    print(f"{len(synthetic)} synthetic-only keys; queries {n}")
    print(f"synthetic share of the top-100 shortlist: mean {np.mean(share):.1%}, median {np.median(share):.1%}")
    print(f"answer in shortlist: as shipped {hit_base / n:.1%}, synthetic-only dropped {hit_drop / n:.1%}")


if __name__ == "__main__":
    main()
