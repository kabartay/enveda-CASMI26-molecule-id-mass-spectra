"""Probe collision-energy-matched merged library matching (MergedLib) for weak molecules' rank 1.

    .venv/bin/python scripts/experiments/merged_lib_probe.py [--tau 0.825] [--pad 10] [--margin 0.10]

Many test spectra are merged acquisitions over several collision energies, while most library spectra are single-energy,
so single-spectrum cosines stay low and the molecule lands in e160's weak group (no library cosine >= 0.825, external
library left rank 1 alone, positive mode only). Rishabh Bafna's public v11 notebook (read as text) merges, per candidate
structure and adduct, the library spectra whose energies fall inside the query's range and promotes the best merged
match to rank 1 above a calibrated score. This probe measures that rule on held-out enveda-np-examples molecules (same
timsTOF as the test) before any fork is changed:

* class 1 (``--disjoint`` off): the query's own np-examples spectra are hidden, other libraries keep the structure. A
  promotion is right when the merged top 1 is the answer.
* class 2 (``--disjoint``): every spectrum of the answer structure is hidden. Every promotion is wrong; in e160 it would
  displace a rank 1 that came from another channel.

For weak queries it prints, per score threshold, how many queries the rule promotes and how many promotions are right,
with the single-spectrum library top 1 for reference. INFERRED limits: our cosine and cleaning differ from e160's
library_max and from the v11 fragment + neutral-loss score; np-examples answers are studied compounds.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.adapters.library_index import LibraryIndex
from casmi.adapters.library_search import LibrarySearchConfig, LibrarySearchGenerator
from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.adapters.structure_cache import StructureCache
from casmi.application.evaluate import build_holdout
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.folds import fold_of
from casmi.domain.peaks import CleaningConfig, clean_peaks, cosine_many
from casmi.domain.spectrum import MoleculeQuery, Spectrum

NP = "enveda-np-examples"
BIN_DA = 0.01
THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)


@dataclass(frozen=True, slots=True)
class LibSpectrum:
    """A library spectrum kept for merging: its source library, adduct, energies and peaks."""

    library: str
    adduct: str
    energies: tuple[float, ...]
    precursor_mz: float
    mz: np.ndarray
    intensity: np.ndarray


@dataclass(frozen=True, slots=True)
class WeakQuery:
    """A weak held-out molecule: its fold, spectra, library leader and candidate structure keys."""

    answer: str
    fold: int
    spectra: tuple[Spectrum, ...]
    leader: str | None
    candidates: tuple[str, ...]


def merge(peaks: list[tuple[np.ndarray, np.ndarray, float]], cleaning: CleaningConfig) -> tuple[np.ndarray, np.ndarray]:
    """One cleaned spectrum from several: base-peak-normalised intensities summed on a ``BIN_DA`` grid."""
    if not peaks:
        return np.empty(0), np.empty(0)
    mz = np.concatenate([p[0] for p in peaks])
    inten = np.concatenate([p[1] / max(float(p[1].max()), 1e-12) for p in peaks if p[1].size] or [np.empty(0)])
    if mz.size == 0 or inten.size != mz.size:
        return np.empty(0), np.empty(0)
    bins = np.round(mz / BIN_DA).astype(np.int64)
    _, inverse = np.unique(bins, return_inverse=True)
    summed = np.bincount(inverse, weights=inten)
    centre = np.bincount(inverse, weights=mz * inten) / np.maximum(summed, 1e-12)

    return clean_peaks(centre, summed, max(p[2] for p in peaks), cleaning)


def cosine(q: tuple[np.ndarray, np.ndarray], r: tuple[np.ndarray, np.ndarray]) -> float:
    """Cosine of two cleaned spectra (0 when either is empty)."""
    if q[0].size == 0 or r[0].size == 0:
        return 0.0
    scores, _ = cosine_many(q[0], q[1], r[0], r[1], np.zeros(r[0].size, dtype=np.int64), 1, BIN_DA)
    return float(scores[0])


def in_range(energies: tuple[float, ...], lo: float, hi: float) -> bool:
    """True when every energy of a library spectrum lies inside ``[lo, hi]``."""
    return bool(energies) and all(lo <= e <= hi for e in energies)


def merged_scores(
    q: WeakQuery, library: dict[str, list[LibSpectrum]], pad: float, cleaning: CleaningConfig
) -> dict[str, float]:
    """Best merged cosine per candidate over the query's adducts; energy-matched library spectra, else all of them."""
    by_adduct: dict[str, list[Spectrum]] = defaultdict(list)
    for s in q.spectra:
        by_adduct[s.adduct].append(s)
    out: dict[str, float] = {}
    for adduct, spectra in by_adduct.items():
        merged_q = merge([(s.mz, s.intensity, s.precursor_mz) for s in spectra], cleaning)
        energies = [e for s in spectra for e in s.collision_energy_ev]
        lo, hi = (min(energies) - pad, max(energies) + pad) if energies else (-np.inf, np.inf)
        for key in q.candidates:
            refs = [
                r
                for r in library.get(key, ())
                if r.adduct == adduct and not (r.library == NP and fold_of(key) == q.fold)
            ]
            matched = [r for r in refs if in_range(r.energies, lo, hi)] or refs
            if not matched:
                continue
            score = cosine(merged_q, merge([(r.mz, r.intensity, r.precursor_mz) for r in matched], cleaning))
            out[key] = max(out.get(key, 0.0), score)
    return out


def weak_queries(
    args: argparse.Namespace, index: LibraryIndex, queries: list[MoleculeQuery], folds: dict
) -> list[WeakQuery]:
    """Held-out queries in e160's weak group by our single-spectrum library search."""
    out = []
    for fold in range(5):
        allowed = index.mask_excluding_structures([fold]) if args.disjoint else index.mask_excluding([NP], [fold])
        search = LibrarySearchGenerator(
            index, LibrarySearchConfig(ppm=10.0, mass_offset_ppm=1.5, max_candidates=args.candidates), allowed=allowed
        )
        for q in (q for q in queries if folds[q.molecule_id] == fold):
            if not all(str(s.ionization_mode).lower().startswith("pos") for s in q.spectra):
                continue
            lib = search.generate(q)
            best = max((c.features.get("library_cosine", 0.0) for c in lib), default=0.0)
            if best >= args.tau:
                continue
            leader = lib[0].key if lib and lib[0].score > 0 else None
            out.append(WeakQuery(q.molecule_id, fold, tuple(q.spectra), leader, tuple(c.key for c in lib)))
    return out


def main() -> None:
    """Print promotion counts and precision per merged-score threshold for weak held-out molecules."""
    p = argparse.ArgumentParser()
    p.add_argument("--tau", type=float, default=0.825)
    p.add_argument("--pad", type=float, default=10.0, help="eV padding around the query's energy range")
    p.add_argument(
        "--margin", type=float, default=0.10, help="promoted structure must beat the leader's merged score by this"
    )
    p.add_argument("--candidates", type=int, default=50)
    p.add_argument("--disjoint", action="store_true", help="hide every spectrum of the answer structure (class 2)")
    args = p.parse_args()
    structures = StructureCache.load(Path("data/cache/structure_keys.parquet"))
    source = ParquetReferenceSource(Path("data/raw/train.parquet"), max_abs_ppm=20.0, structures=structures)
    holdout = build_holdout(source.references(libraries=[NP]), list(range(5)), set(TEST_ADDUCTS), 1000.0, None)
    index = LibraryIndex.load(Path("data/cache/library_index"))
    weak = weak_queries(args, index, holdout.queries, holdout.folds)
    wanted = {k for q in weak for k in q.candidates}
    library: dict[str, list[LibSpectrum]] = defaultdict(list)
    for ref in source.references():
        key = ref.structure.ik14
        if key not in wanted or (args.disjoint and any(key == q.answer for q in weak)):
            continue
        s = ref.spectrum
        library[key].append(
            LibSpectrum(ref.library, s.adduct, s.collision_energy_ev, s.precursor_mz, s.mz, s.intensity)
        )
    rows = []
    for q in weak:
        scores = merged_scores(q, library, args.pad, index.cleaning)
        top = max(scores, key=scores.get) if scores else None
        rows.append(
            {
                "fold": q.fold,
                "leader": q.leader,
                "answer": q.answer,
                "top": top,
                "top_score": scores.get(top, 0.0) if top else 0.0,
                "leader_score": scores.get(q.leader, 0.0) if q.leader else 0.0,
                "answer_scored": q.answer in scores,
            }
        )
    mode = "class 2 (disjoint)" if args.disjoint else "class 1"
    print(
        f"{mode}: queries {len(holdout.queries)}; weak {len(rows)} at tau {args.tau}, positive mode only;"
        f" pad {args.pad} eV, margin {args.margin}"
    )
    print(
        f"  answer scored by merged matching: {sum(r['answer_scored'] for r in rows)};"
        f" single-spectrum top 1 right: {sum(r['leader'] == r['answer'] for r in rows)};"
        f" merged top 1 right: {sum(r['top'] == r['answer'] for r in rows)}"
    )
    print("  threshold  promoted  right  broke(leader was right)  per fold promoted")
    for t in THRESHOLDS:
        promoted = [
            r
            for r in rows
            if r["top"] is not None
            and r["top"] != r["leader"]
            and r["top_score"] >= t
            and r["top_score"] - r["leader_score"] >= args.margin
        ]
        right = sum(r["top"] == r["answer"] for r in promoted)
        broke = sum(r["leader"] == r["answer"] for r in promoted)
        folds = [sum(r["fold"] == f for r in promoted) for f in range(5)]
        print(f"  {t:9.2f}  {len(promoted):8d}  {right:5d}  {broke:23d}  {folds}")


if __name__ == "__main__":
    main()
