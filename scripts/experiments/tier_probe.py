"""Probe the PubChem tier on held-out queries: window size, answer recall, the answer's documentation rank, time.

    .venv/bin/python scripts/experiments/tier_probe.py [--lib enveda-np-examples] [--ppm 7] [--max 400]

Answers are compared on the standard InChIKey first block the tier stores (the metric key differs for ~1.6% of
structures, so recall here is a slight underestimate). No candidate pool is skipped: this is the tier's own recall.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.adapters.pubchem_tier import PubChemTier, TierConfig, TierGenerator
from casmi.adapters.rdkit_structures import RdkitKeyer
from casmi.adapters.structure_cache import StructureCache
from casmi.application.evaluate import build_holdout
from casmi.domain.adducts import TEST_ADDUCTS


def main() -> None:
    """Print per-query statistics and their summary."""
    p = argparse.ArgumentParser()
    p.add_argument("--lib", action="append")
    p.add_argument("--ppm", type=float, default=7.0)
    p.add_argument("--max", type=int, default=400)
    p.add_argument("--top-n", type=int, default=100)
    args = p.parse_args()
    structures = StructureCache.load(Path("data/cache/structure_keys.parquet"))
    refs = ParquetReferenceSource(Path("data/raw/train.parquet"), max_abs_ppm=20.0, structures=structures).references(
        libraries=args.lib or ["enveda-np-examples"]
    )
    holdout = build_holdout(refs, [0, 1, 2, 3, 4], set(TEST_ADDUCTS), 1000.0, args.max)
    tier = PubChemTier.load()
    gen = TierGenerator(tier, RdkitKeyer(), TierConfig(ppm=args.ppm, top_n=args.top_n))
    sizes, ranks, gen_s = [], [], []
    for q in holdout.queries:
        answer = q.molecule_id
        errors = gen.rows(q)
        rows = np.fromiter(errors, dtype=np.int64, count=len(errors))
        sizes.append(rows.size)
        keys = tier.keys(rows) if rows.size else []
        if answer in keys:
            pop = tier.popularity(rows)
            mine = pop[keys.index(answer)]
            ranks.append(int((pop > mine).sum()) + 1)
        else:
            ranks.append(None)
        t = time.time()
        gen.generate(q)
        gen_s.append(time.time() - t)
    found = [r for r in ranks if r is not None]
    n = len(ranks)
    p90 = np.percentile(sizes, 90)
    print(f"queries {n}; window rows median {np.median(sizes):.0f}, p90 {p90:.0f}, max {max(sizes)}")
    print(f"answer in window: {len(found)} ({len(found) / n:.1%})")
    for k in (1, 5, 25, 100, 300):
        print(f"  documentation rank <= {k}: {sum(r <= k for r in found) / n:.1%}")
    print(f"generate: median {np.median(gen_s):.3f} s, mean {np.mean(gen_s):.3f} s, total {sum(gen_s):.0f} s")


if __name__ == "__main__":
    main()
