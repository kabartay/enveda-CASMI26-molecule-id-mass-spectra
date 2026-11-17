"""Library search: propose structures whose reference spectra match the query's spectra (class 1).

For each query spectrum with a known adduct, the neutral mass implied by its precursor selects a
mass window of references (same ionisation mode); each reference is scored by the cosine of cleaned
peaks. Scores are aggregated per structure over all of the molecule's spectra. Structures in the
window whose references all fall below the cosine floor are still returned, below every matched
structure, ordered by their number of reference spectra (the mass-only fallback).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from casmi.adapters.library_index import LibraryIndex
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.candidates import Candidate
from casmi.domain.peaks import clean_peaks, cosine_many, entropy_many, entropy_probabilities
from casmi.domain.spectrum import MoleculeQuery

AGGREGATIONS = ("max", "top3", "spectrum_mean")
SIMILARITIES = ("cosine", "entropy")


@dataclass(frozen=True, slots=True)
class LibrarySearchConfig:
    """Library-search settings.

    Attributes:
        ppm: Half-width of the neutral-mass window, in ppm of the query mass.
        tolerance_da: Fragment m/z tolerance for the cosine (Da).
        cosine_floor: Reference scores below this count as no match.
        aggregation: ``max`` (best pair), ``top3`` (sum of the three best pairs) or ``spectrum_mean``
            (mean over the query's spectra of each spectrum's best reference; absent counts as 0).
        max_candidates: Candidates returned per query.
        mass_offset_ppm: Systematic precursor error of the instrument (measured minus true); the implied
            neutral mass is divided by 1 + offset before the window (timsTOF: about +1.5 ppm).
        similarity: ``cosine`` (sqrt intensities) or ``entropy`` (spectral entropy similarity with
            entropy weighting, Li et al. 2021).
    """

    ppm: float = 10.0
    tolerance_da: float = 0.01
    cosine_floor: float = 0.1
    aggregation: str = "max"
    max_candidates: int = 100
    similarity: str = "cosine"
    mass_offset_ppm: float = 0.0

    def __post_init__(self) -> None:
        if self.similarity not in SIMILARITIES:
            raise ValueError(f"similarity must be one of {SIMILARITIES}, got {self.similarity!r}")
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got {self.aggregation!r}")


class LibrarySearchGenerator:
    """``CandidateGenerator`` over a ``LibraryIndex``.

    Args:
        index: The reference library.
        config: Search settings.
        allowed: Optional boolean mask over the index's spectra; ``False`` hides a spectrum (validation).
    """

    source = "library"

    def __init__(
        self,
        index: LibraryIndex,
        config: LibrarySearchConfig = LibrarySearchConfig(),
        allowed: np.ndarray | None = None,
    ) -> None:
        self.index = index
        self.config = config
        self.allowed = allowed

    def _window(self, mode: str, mass: float) -> np.ndarray:
        start, stop = self.index.window(mode, mass, self.config.ppm)
        ids = np.arange(start, stop)
        if self.allowed is not None:
            ids = ids[self.allowed[start:stop]]
        return ids

    def generate(self, query: MoleculeQuery) -> list[Candidate]:
        """Ranked candidates for one molecule; empty if no spectrum has a known adduct or a non-empty window."""
        cfg = self.config
        pair_scores: dict[int, list[float]] = defaultdict(list)  # structure -> cosine per (spectrum, ref)
        best_by_spectrum: dict[int, list[float]] = defaultdict(list)
        best_matched: dict[int, int] = {}
        n_refs: dict[int, int] = {}
        mass_error: dict[int, float] = {}
        n_used = 0
        for spectrum in query.spectra:
            adduct = TEST_ADDUCTS.get(spectrum.adduct)
            if adduct is None:
                continue
            mass = adduct.neutral_mass(spectrum.precursor_mz) / (1.0 + cfg.mass_offset_ppm * 1e-6)
            ids = self._window(spectrum.ionization_mode, mass)
            if ids.size == 0:
                continue
            n_used += 1
            structures = self.index.spec_structure[ids]
            for sid, count in zip(*np.unique(structures, return_counts=True), strict=True):
                n_refs[int(sid)] = max(n_refs.get(int(sid), 0), int(count))
                err = abs(self.index.structure_mass[sid] - mass) / mass * 1e6
                mass_error[int(sid)] = min(mass_error.get(int(sid), np.inf), err)
            q_mz, q_int = clean_peaks(spectrum.mz, spectrum.intensity, spectrum.precursor_mz, self.index.cleaning)
            ref_mz, ref_int, owner = self.index.peaks_of(ids)
            if cfg.similarity == "entropy":
                q_p = entropy_probabilities(q_int)
                ref_p = entropy_probabilities(ref_int, owner, ids.size)
                scores, matched = entropy_many(q_mz, q_p, ref_mz, ref_p, owner, ids.size, cfg.tolerance_da)
            else:
                scores, matched = cosine_many(q_mz, q_int, ref_mz, ref_int, owner, ids.size, cfg.tolerance_da)
            spectrum_best: dict[int, float] = {}
            for pos in np.nonzero(scores >= cfg.cosine_floor)[0]:
                sid, score = int(structures[pos]), float(scores[pos])
                pairs = pair_scores[sid]
                if not pairs or score > max(pairs):
                    best_matched[sid] = int(matched[pos])
                pairs.append(score)
                spectrum_best[sid] = max(score, spectrum_best.get(sid, 0.0))
            for sid, score in spectrum_best.items():
                best_by_spectrum[sid].append(score)
        candidates = []
        for sid, refs in n_refs.items():
            pairs = pair_scores.get(sid)
            if pairs:
                if cfg.aggregation == "max":
                    score = max(pairs)
                elif cfg.aggregation == "top3":
                    score = sum(sorted(pairs, reverse=True)[:3])
                else:
                    score = sum(best_by_spectrum[sid]) / n_used
            else:
                score = -1.0 / (1.0 + refs)  # mass-only fallback: below every match, most-measured first
            features = {
                "library_cosine": max(pairs) if pairs else 0.0,
                "library_matched_peaks": float(best_matched.get(sid, 0)),
                "library_n_refs": float(refs),
                "library_n_matching_refs": float(len(pairs or ())),
                "library_mass_error_ppm": float(mass_error[sid]),
            }
            candidates.append(Candidate(self.index.smiles[sid], self.index.keys[sid], score, self.source, features))
        candidates.sort(key=lambda c: -c.score)
        return candidates[: cfg.max_candidates]
