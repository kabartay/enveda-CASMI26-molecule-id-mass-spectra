"""Fragment explanation: how much of a spectrum a candidate's bond-cleavage fragments explain.

A MetFrag-style score (Wolf et al., BMC Bioinformatics 11, 148 (2010)) without training: cut one or
two bonds of the candidate's heavy-atom graph, take the monoisotopic mass of every connected piece
(heavy atoms plus their hydrogens), allow -2..+2 hydrogen rearrangements, protonate (positive mode) or
deprotonate (negative mode), and report the share of the spectrum's sqrt intensity that falls within
the tolerance of a fragment ion.

Only cuts that split the graph matter. One cut splits it only at a bridge (a bond in no ring); a pair
of cuts adds new pieces only when both bonds are bridges or both are ring bonds, so mixed pairs are
skipped. Molecules with more than ``max_bonds`` bonds get single cuts only.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import numpy as np
from rdkit import Chem
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from casmi.domain.candidates import Candidate
from casmi.domain.peaks import CleaningConfig, clean_peaks
from casmi.domain.spectrum import MoleculeQuery

H_MASS = 1.00782503207
PROTON = H_MASS - 0.00054857990
_TABLE = Chem.GetPeriodicTable()
LINEAR = CleaningConfig(intensity_power=1.0)
"""Peak cleaning for explanation: the library-search curation with linear intensities."""


def _graph(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Per-atom masses (with hydrogens), bond end pairs and a ring flag per bond; ``None`` if unparsable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    weights = np.array(
        [_TABLE.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H_MASS for a in mol.GetAtoms()]
    )
    ends = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], dtype=np.int64).reshape(-1, 2)
    in_ring = np.array([b.IsInRing() for b in mol.GetBonds()], dtype=bool)
    return weights, ends, in_ring


def _pieces(weights: np.ndarray, ends: np.ndarray, removed: tuple[int, ...]) -> np.ndarray:
    """Masses of the connected pieces left after removing the bonds in ``removed``."""
    keep = np.ones(len(ends), dtype=bool)
    keep[list(removed)] = False
    e = ends[keep]
    n = len(weights)
    graph = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    n_parts, labels = connected_components(graph, directed=False)
    if n_parts == 1:
        return np.empty(0)
    return np.bincount(labels, weights=weights, minlength=n_parts)


@lru_cache(maxsize=200_000)
def fragment_masses(smiles: str, max_breaks: int = 2, max_bonds: int = 34) -> tuple[float, ...]:
    """Sorted distinct neutral masses of the molecule and its one- and two-cut pieces (Da)."""
    g = _graph(smiles)
    if g is None:
        return ()
    weights, ends, in_ring = g
    masses = {round(float(weights.sum()), 6)}
    bridges = [i for i in range(len(ends)) if not in_ring[i]]
    for i in bridges:
        masses.update(np.round(_pieces(weights, ends, (i,)), 6).tolist())
    if max_breaks >= 2 and len(ends) <= max_bonds:
        rings = [i for i in range(len(ends)) if in_ring[i]]
        for pair in [*combinations(bridges, 2), *combinations(rings, 2)]:
            masses.update(np.round(_pieces(weights, ends, pair), 6).tolist())
    return tuple(sorted(masses))


def explained_intensity(
    masses: tuple[float, ...] | np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    positive: bool,
    tolerance_da: float = 0.01,
    h_shifts: tuple[int, ...] = (-2, -1, 0, 1, 2),
) -> float:
    """Share of the spectrum's sqrt intensity within ``tolerance_da`` of a fragment ion.

    Args:
        masses: Neutral fragment masses from ``fragment_masses``.
        mz: Peak m/z values, ascending.
        intensity: Linear peak intensities.
        positive: Ionisation mode (adds a proton if true, removes one otherwise).
    """
    if len(masses) == 0 or mz.size == 0:
        return 0.0
    base = np.asarray(masses, dtype=np.float64)
    charge = PROTON if positive else -PROTON
    ions = np.sort(np.concatenate([base + dh * H_MASS + charge for dh in h_shifts]))
    weight = np.sqrt(np.clip(np.asarray(intensity, dtype=np.float64), 0.0, None))
    total = weight.sum()
    if total <= 0:
        return 0.0
    idx = np.searchsorted(ions, mz)
    near = np.minimum(
        np.abs(ions[np.clip(idx, 0, ions.size - 1)] - mz), np.abs(ions[np.clip(idx - 1, 0, ions.size - 1)] - mz)
    )
    return float(weight[near <= tolerance_da].sum() / total)


class FragmentScorer:
    """``CandidateRanker`` that adds fragment explanation to pool candidates.

    The best ``top_n`` pool candidates by current score get ``frag_explained`` (the best share over the
    molecule's spectra) as a feature and ``weight * frag_explained`` added to their score; other
    candidates pass through unchanged.

    Args:
        weight: Score added per unit of explained intensity.
        top_n: Pool candidates scored per molecule (fragment enumeration costs ~0.1 s each).
        tolerance_da: Fragment m/z tolerance.
    """

    def __init__(self, weight: float = 1.0, top_n: int = 100, tolerance_da: float = 0.01) -> None:
        self.weight = weight
        self.top_n = top_n
        self.tolerance_da = tolerance_da

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates; the best pool candidates rescored."""
        spectra = []
        for s in query.spectra:
            mz, inten = clean_peaks(s.mz, s.intensity, s.precursor_mz, LINEAR)
            if mz.size:
                spectra.append((mz, inten, s.ionization_mode == "positive"))
        pool = sorted((i for i, c in enumerate(candidates) if c.source == "pool"), key=lambda i: -candidates[i].score)
        out = list(candidates)
        for i in pool[: self.top_n]:
            c = candidates[i]
            masses = fragment_masses(c.smiles)
            frag = max(
                (explained_intensity(masses, mz, inten, pos, self.tolerance_da) for mz, inten, pos in spectra),
                default=0.0,
            )
            out[i] = replace(c, score=c.score + self.weight * frag, features={**c.features, "frag_explained": frag})
        return out
