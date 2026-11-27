"""Probe the A5 fingerprint model as a candidate source: does it find answers the pool's prior leaves out?

    .venv/bin/python scripts/experiments/fp_source_probe.py [--fp-models DIR] [--max 400]

Disjoint protocol on np-examples (each fold's structures lose their training spectra, as in ``evaluate``), pool
settings of the shipped pipeline (7 ppm, offset 1.5, popularity 0.1, PubChemLite). For every query, every proposable
pool structure in the window is scored twice: by the prior (what selects today's top 100) and by the fold's
fingerprint model (fp_ll, the sum of the molecule's logits over the structure's Morgan bits). Prints the answer's
recall at K under each order and under the union "prior top 100 + fp top K", plus window sizes and scoring time.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from casmi.adapters import fingerprint_model
from casmi.adapters.library_index import LibraryIndex
from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.adapters.pool_retrieval import PoolRetrievalConfig, PoolRetrievalGenerator, PriorWeights
from casmi.application.evaluate import build_holdout
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.interfaces.cli import (
    LIBRARY_INDEX,
    MAX_ABS_PPM,
    MIN_BASE_PEAK,
    cache_dir,
    data_dir,
    load_pool,
    load_structures,
)

KS = (1, 5, 25, 100, 300)


def rank_of(values: np.ndarray, i: int) -> int:
    """1-based rank of entry ``i`` when ``values`` are sorted descending (ties count against it)."""
    return int((values > values[i]).sum()) + 1


def main() -> None:
    """Print recall at K for the prior order, the fingerprint order and their union."""
    p = argparse.ArgumentParser()
    p.add_argument("--fp-models", type=Path, default=Path("data/cache/fp_models/h2048s005-e300/e120"))
    p.add_argument("--max", type=int, default=400)
    p.add_argument("--keep", type=int, default=100, help="prior top N kept today")
    args = p.parse_args()
    index = LibraryIndex.load(cache_dir() / LIBRARY_INDEX)
    refs = ParquetReferenceSource(
        data_dir() / "train.parquet", max_abs_ppm=MAX_ABS_PPM, structures=load_structures()
    ).references(libraries=["enveda-np-examples"])
    folds = [0, 1, 2, 3, 4]
    holdout = build_holdout(refs, folds, set(TEST_ADDUCTS), MIN_BASE_PEAK, args.max)
    pool = load_pool(index, with_pubchemlite=True)
    assert pool is not None
    rows = []  # (fold, window size, in window, prior rank, fp rank, fp rank outside prior top keep)
    score_s = []
    for fold in folds:
        allowed = index.mask_excluding_structures([fold])
        hidden = set(index.keys) - index.structures_with_spectra(allowed)
        config = PoolRetrievalConfig(
            ppm=7.0, mass_offset_ppm=1.5, weights=PriorWeights(popularity=0.1), max_candidates=10**9
        )
        gen = PoolRetrievalGenerator(pool, config, hidden)
        model = fingerprint_model.FingerprintMLP.load(args.fp_models / f"fold{fold}.npz")
        for q in (q for q in holdout.queries if holdout.folds[q.molecule_id] == fold):
            cands = gen.generate(q)  # every proposable structure in the window, best prior first
            keys = [c.key for c in cands]
            if q.molecule_id not in keys:
                rows.append((fold, len(cands), False, None, None, None))
                continue
            a = keys.index(q.molecule_id)
            t = time.time()
            z = model.molecule_logits(q)
            ll = np.full(len(cands), -np.inf)
            if z is not None:
                for i, c in enumerate(cands):
                    bits = fingerprint_model.morgan_bits(c.smiles)
                    if bits is not None:
                        ll[i] = float(z[bits].sum())
            score_s.append(time.time() - t)
            prior_rank = a + 1  # candidates are sorted by prior
            fp_rank = rank_of(ll, a)
            outside = ll[args.keep :]  # fp order among structures the prior top N leaves out
            fp_rank_out = rank_of(outside, a - args.keep) if a >= args.keep else None
            rows.append((fold, len(cands), True, prior_rank, fp_rank, fp_rank_out))
    n = len(rows)
    sizes = [r[1] for r in rows]
    inw = [r for r in rows if r[2]]
    print(f"queries {n}; window median {np.median(sizes):.0f}, p90 {np.percentile(sizes, 90):.0f}, max {max(sizes)}")
    print(f"answer in window: {len(inw)} ({len(inw) / n:.1%})")
    print(f"recall@K over all queries:   prior    fp    prior top-{args.keep} + fp top-K outside it")
    for k in KS:
        pr = sum(r[3] <= k for r in inw) / n
        fp = sum(r[4] <= k for r in inw) / n
        union = sum(r[3] <= args.keep or (r[5] is not None and r[5] <= k) for r in inw) / n
        print(f"  K={k:<4}                    {pr:6.1%} {fp:6.1%} {union:6.1%}")
    for fold in folds:
        f = [r for r in inw if r[0] == fold]
        nf = sum(r[0] == fold for r in rows)
        print(
            f"  fold {fold}: n {nf}, prior top-{args.keep} {sum(r[3] <= args.keep for r in f) / nf:.1%}, "
            f"+fp top-100 {sum(r[3] <= args.keep or (r[5] is not None and r[5] <= 100) for r in f) / nf:.1%}"
        )
    print(f"fp scoring of the window: median {np.median(score_s):.2f} s, mean {np.mean(score_s):.2f} s per molecule")


if __name__ == "__main__":
    main()
