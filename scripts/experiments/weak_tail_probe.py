"""Probe a PubChem-tier tail for weak molecules: what would ranks 2-25 earn if the tier filled them?

    .venv/bin/python scripts/experiments/weak_tail_probe.py [--fp-models DIR] [--ppm 7] [--tau 0.825]

The e160 lineage keeps rank 1 for its weak group (no library cosine >= 0.825, positive mode only), and public board
probes put about 0.001 of score at its ranks 2-25. This probe measures, on held-out enveda-np-examples molecules (same
timsTOF as the test; five folds, each scored by the fingerprint model trained without it), how much a tier tail would
earn there instead. Each query's own np-examples spectra are hidden from the library (other libraries keep theirs, as
for a class-1 test molecule; with ``--disjoint`` every spectrum of the structure is hidden, as for class 2), the weak
test is applied with our cosine, our library top 1 stands in for e160's rank 1,
and the tier fills ranks 2-25 in one of three orders: documentation (how the tier and e160's DocPrior select), the
fingerprint model (fp_ll), or both z-scores summed. Prints the tail's mean reciprocal rank over weak queries and over
all queries, per fold, with a paired bootstrap 95% CI. INFERRED limits: np-examples answers are studied compounds, so
the documentation order is flattered here, and our cosine differs from e160's library_max.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from casmi.adapters import fingerprint_model
from casmi.adapters.library_index import LibraryIndex
from casmi.adapters.library_search import LibrarySearchConfig, LibrarySearchGenerator
from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.adapters.pubchem_tier import PubChemTier, TierConfig, TierGenerator
from casmi.adapters.rdkit_structures import RdkitKeyer
from casmi.adapters.structure_cache import StructureCache
from casmi.application.evaluate import build_holdout
from casmi.domain.adducts import TEST_ADDUCTS

ORDERS = ("documentation", "fingerprint", "combined")
TAIL = 24  # ranks 2-25


def z(values: np.ndarray) -> np.ndarray:
    """Z-scores of ``values`` (zeros when they are constant)."""
    sd = values.std()
    return (values - values.mean()) / sd if sd > 1e-12 else np.zeros_like(values)


def tail_rr(order: np.ndarray, keys: list[str], answer: str, leader: str | None) -> float:
    """Reciprocal rank of ``answer`` when the first ``TAIL`` keys of ``order`` (``leader`` skipped) fill ranks 2-25."""
    rank = 2
    for i in order:
        key = keys[int(i)]
        if key == leader:
            continue
        if key == answer:
            return 1.0 / rank
        rank += 1
        if rank > TAIL + 1:
            break
    return 0.0


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the mean of ``values``."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, (n, values.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    """Print the tail's earnings per order, over weak queries and over all queries."""
    p = argparse.ArgumentParser()
    p.add_argument("--fp-models", type=Path, default=Path("data/cache/fp_models/h2048s005-e300/e120"))
    p.add_argument("--ppm", type=float, default=7.0)
    p.add_argument("--tau", type=float, default=0.825, help="weak when the best library cosine is below this")
    p.add_argument("--max", type=int, default=None)
    p.add_argument("--disjoint", action="store_true", help="hide every spectrum of the answer structure (class 2)")
    args = p.parse_args()
    structures = StructureCache.load(Path("data/cache/structure_keys.parquet"))
    refs = ParquetReferenceSource(Path("data/raw/train.parquet"), max_abs_ppm=20.0, structures=structures).references(
        libraries=["enveda-np-examples"]
    )
    folds = [0, 1, 2, 3, 4]
    holdout = build_holdout(refs, folds, set(TEST_ADDUCTS), 1000.0, args.max)
    index = LibraryIndex.load(Path("data/cache/library_index"))
    tier = PubChemTier.load()
    gen = TierGenerator(tier, RdkitKeyer(), TierConfig(ppm=args.ppm, mass_offset_ppm=1.5))
    rows = []  # (fold, weak, leader correct, in window, tail rr per order)
    for fold in folds:
        model = fingerprint_model.FingerprintMLP.load(args.fp_models / f"fold{fold}.npz")
        search = LibrarySearchGenerator(
            index,
            LibrarySearchConfig(ppm=10.0, mass_offset_ppm=1.5, max_candidates=5),
            allowed=(
                index.mask_excluding_structures([fold])
                if args.disjoint
                else index.mask_excluding(["enveda-np-examples"], [fold])
            ),
        )
        for q in (q for q in holdout.queries if holdout.folds[q.molecule_id] == fold):
            lib = search.generate(q)
            best = max((c.features.get("library_cosine", 0.0) for c in lib), default=0.0)
            positive = all(str(s.ionization_mode).lower().startswith("pos") for s in q.spectra)
            weak = best < args.tau and positive
            leader = lib[0].key if lib else None
            answer = q.molecule_id
            ids = np.fromiter(gen.rows(q), dtype=np.int64)
            keys = tier.keys(ids) if ids.size else []
            rr = dict.fromkeys(ORDERS, 0.0)
            if weak and leader != answer and answer in keys:
                logits = model.molecule_logits(q)
                ll = np.full(ids.size, -np.inf)
                if logits is not None:
                    for i, row in enumerate(ids):
                        bits = fingerprint_model.morgan_bits(tier.smiles(int(row)))
                        if bits is not None:
                            ll[i] = float(logits[bits].sum())
                doc = tier.popularity(ids).astype(float)
                finite = np.isfinite(ll)
                filled = np.where(finite, ll, ll[finite].min() if finite.any() else 0.0)
                orders = {
                    "documentation": np.lexsort((-filled, -doc)),
                    "fingerprint": np.lexsort((-doc, -filled)),
                    "combined": np.argsort(-(z(doc) + z(filled)), kind="stable"),
                }
                rr = {name: tail_rr(order, keys, answer, leader) for name, order in orders.items()}
            rows.append((fold, weak, leader == answer, answer in keys, rr))
    n = len(rows)
    weak_rows = [r for r in rows if r[1]]
    print(f"queries {n}; weak {len(weak_rows)} ({len(weak_rows) / n:.1%}) at tau {args.tau}, positive mode only")
    print(f"  weak with library top 1 correct: {sum(r[2] for r in weak_rows)}; answer in tier window: "
          f"{sum(r[3] for r in weak_rows)}")
    print("tail MRR (ranks 2-25)      over weak          over all queries   95% CI over all      folds over all")
    for name in ORDERS:
        all_rr = np.array([r[4][name] for r in rows])
        weak_rr = np.array([r[4][name] for r in weak_rows]) if weak_rows else np.zeros(1)
        lo, hi = bootstrap_ci(all_rr)
        per_fold = [np.mean([r[4][name] for r in rows if r[0] == f]) for f in folds]
        print(f"  {name:<14}           {weak_rr.mean():.4f}             {all_rr.mean():.4f}           "
              f"[{lo:.4f}, {hi:.4f}]   {' '.join(f'{v:.4f}' for v in per_fold)}")
        hits = sum(r[4][name] > 0 for r in weak_rows)
        print(f"    weak queries with the answer in the tail: {hits}")


if __name__ == "__main__":
    main()
