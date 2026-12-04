"""Probe the A5 fingerprint model as the selector of PubChem tier candidates (step 1 of a fingerprint-scored tier).

    .venv/bin/python scripts/experiments/tier_fp_probe.py [--fp-models DIR] [--ppm 7] [--max 400]

For held-out np-examples queries (five folds; each fold scored by the fingerprint model trained without it), every
tier structure in the mass window is ordered three ways: by documentation (ln(1+SIDs) + ln(1+PMIDs), how the tier
selects today), by the fingerprint model (fp_ll, the sum of the molecule's logits over the structure's Morgan bits),
and by the sum of both z-scores. Prints the answer's recall at K for each order and for the union "documentation top
100 + fingerprint top K". np-examples answers are studied compounds, so this set flatters documentation; a fingerprint
order that comes close here is the signal worth building on. Answers are compared on the standard InChIKey first
block the tier stores (the metric key differs for about 1.6%, so recall is a slight underestimate).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from casmi.adapters import fingerprint_model
from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.adapters.pubchem_tier import PubChemTier, TierConfig, TierGenerator
from casmi.adapters.rdkit_structures import RdkitKeyer
from casmi.adapters.structure_cache import StructureCache
from casmi.application.evaluate import build_holdout
from casmi.domain.adducts import TEST_ADDUCTS

KS = (1, 5, 25, 100, 300)


def rank_of(values: np.ndarray, i: int) -> int:
    """1-based rank of entry ``i`` when ``values`` are sorted descending (ties count against it)."""
    return int((values > values[i]).sum()) + 1


def z(values: np.ndarray) -> np.ndarray:
    """Z-scores of ``values`` (zeros when they are constant)."""
    sd = values.std()
    return (values - values.mean()) / sd if sd > 1e-12 else np.zeros_like(values)


def main() -> None:
    """Print recall at K for the documentation, fingerprint and combined orders, and the union."""
    p = argparse.ArgumentParser()
    p.add_argument("--fp-models", type=Path, default=Path("data/cache/fp_models/h2048s005-e300/e120"))
    p.add_argument("--ppm", type=float, default=7.0)
    p.add_argument("--max", type=int, default=400)
    p.add_argument("--keep", type=int, default=100, help="documentation top N the tier keeps today")
    args = p.parse_args()
    structures = StructureCache.load(Path("data/cache/structure_keys.parquet"))
    refs = ParquetReferenceSource(Path("data/raw/train.parquet"), max_abs_ppm=20.0, structures=structures).references(
        libraries=["enveda-np-examples"]
    )
    folds = [0, 1, 2, 3, 4]
    holdout = build_holdout(refs, folds, set(TEST_ADDUCTS), 1000.0, args.max)
    tier = PubChemTier.load()
    gen = TierGenerator(tier, RdkitKeyer(), TierConfig(ppm=args.ppm, mass_offset_ppm=1.5))
    rows_out = []  # (fold, window, doc rank, fp rank, combined rank, fp rank outside doc top keep) or None ranks
    seconds = []
    for fold in folds:
        model = fingerprint_model.FingerprintMLP.load(args.fp_models / f"fold{fold}.npz")
        for q in (q for q in holdout.queries if holdout.folds[q.molecule_id] == fold):
            rows = np.fromiter(gen.rows(q), dtype=np.int64)
            keys = tier.keys(rows) if rows.size else []
            if q.molecule_id not in keys:
                rows_out.append((fold, rows.size, None, None, None, None))
                continue
            a = keys.index(q.molecule_id)
            t = time.time()
            logits = model.molecule_logits(q)
            ll = np.full(rows.size, -np.inf)
            if logits is not None:
                for i, row in enumerate(rows):
                    bits = fingerprint_model.morgan_bits(tier.smiles(int(row)))
                    if bits is not None:
                        ll[i] = float(logits[bits].sum())
            seconds.append(time.time() - t)
            doc = tier.popularity(rows).astype(float)
            finite = np.isfinite(ll)
            ll_filled = np.where(finite, ll, ll[finite].min() if finite.any() else 0.0)
            both = z(doc) + z(ll_filled)
            doc_rank = rank_of(doc, a)
            order = np.lexsort((-ll, -doc))  # documentation order, ties by fingerprint
            kept = set(order[: args.keep].tolist())
            outside = np.array([ll[i] if i not in kept else -np.inf for i in range(rows.size)])
            fp_out = rank_of(outside, a) if a not in kept else None
            rows_out.append((fold, rows.size, doc_rank, rank_of(ll, a), rank_of(both, a), (a in kept, fp_out)))
    n = len(rows_out)
    found = [r for r in rows_out if r[2] is not None]
    sizes = [r[1] for r in rows_out]
    print(f"queries {n}; window median {np.median(sizes):.0f}, p90 {np.percentile(sizes, 90):.0f}, max {max(sizes)}")
    print(f"answer in window: {len(found)} ({len(found) / n:.1%})")
    print(f"recall@K over all queries:  documentation  fingerprint  combined  doc top-{args.keep} + fp top-K outside")
    for k in KS:
        d = sum(r[2] <= k for r in found) / n
        f = sum(r[3] <= k for r in found) / n
        c = sum(r[4] <= k for r in found) / n
        u = sum(r[5][0] or (r[5][1] is not None and r[5][1] <= k) for r in found) / n
        print(f"  K={k:<4}                    {d:6.1%}        {f:6.1%}     {f'{c:.1%}':>6}    {u:6.1%}")
    for fold in folds:
        nf = sum(r[0] == fold for r in rows_out)
        f = [r for r in found if r[0] == fold]
        kept = sum(r[5][0] for r in f) / nf
        plus = sum(r[5][0] or (r[5][1] is not None and r[5][1] <= 100) for r in f) / nf
        print(f"  fold {fold}: n {nf}, doc top-{args.keep} {kept:.1%}, + fp top-100 outside {plus:.1%}")
    print(f"fp scoring of the window: median {np.median(seconds):.2f} s, mean {np.mean(seconds):.2f} s per molecule")


if __name__ == "__main__":
    main()
