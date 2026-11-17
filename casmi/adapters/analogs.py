"""Analogue propagation: structures related to the query's spectral analogues rank higher.

A class-2 molecule has no reference spectra, but molecules that share its scaffold often do, at a
different mass. For each query spectrum, every training structure within ``window_da`` of the query's
neutral mass is compared through one representative spectrum (the one with the most peaks, per
structure and ionisation mode), by the larger of the plain cosine and the cosine after shifting the
reference's peaks by the mass difference (fragments that keep the modification move with it). The best
``n_analogs`` structures are the analogues; a pool candidate then scores
max over analogues of Tanimoto(candidate, analogue) x similarity ** ``sim_power``.

Representatives are chosen among the spectra a validation mask allows, so a held-out structure never
serves as its own analogue.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from casmi.adapters.library_index import MODES, LibraryIndex
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.candidates import Candidate
from casmi.domain.peaks import clean_peaks, cosine_many
from casmi.domain.spectrum import MoleculeQuery

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=500_000)
def fingerprint(smiles: str) -> DataStructs.ExplicitBitVect | None:
    """Morgan radius-2, 2048-bit fingerprint of ``smiles``, or ``None`` if it does not parse."""
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else _MORGAN.GetFingerprint(mol)


@dataclass(frozen=True, slots=True)
class Representatives:
    """One spectrum per (structure, ionisation mode), sorted by structure mass within each mode."""

    spectra: dict[str, np.ndarray]
    masses: dict[str, np.ndarray]

    @classmethod
    def build(cls, index: LibraryIndex, allowed: np.ndarray | None = None) -> Representatives:
        """Pick the allowed spectrum with the most peaks for every structure and mode."""
        n_peaks = np.diff(index.peak_offsets)
        spectra, masses = {}, {}
        for mode in MODES:
            start, stop = index.mode_bounds.get(mode, (0, 0))
            ids = np.arange(start, stop)
            if allowed is not None:
                ids = ids[allowed[start:stop]]
            ids = ids[n_peaks[ids] > 0]
            structure = index.spec_structure[ids]
            order = np.lexsort((-n_peaks[ids], structure))
            ids, structure = ids[order], structure[order]
            first = np.ones(ids.size, dtype=bool)
            first[1:] = structure[1:] != structure[:-1]
            ids = ids[first]
            mass = index.structure_mass[index.spec_structure[ids]]
            keep = np.isfinite(mass)
            ids, mass = ids[keep], mass[keep]
            by_mass = np.argsort(mass, kind="stable")
            spectra[mode], masses[mode] = ids[by_mass], mass[by_mass]
        return cls(spectra, masses)


class AnalogScorer:
    """``CandidateRanker`` that adds analogue propagation to pool candidates.

    Args:
        index: The training library.
        representatives: Representative spectra (built with the fold's mask during validation).
        weight: Score added per unit of the analogue score.
        window_da: Mass range of analogues around the query's neutral mass.
        n_analogs: Analogues kept per molecule.
        sim_power: Exponent on the analogue similarity.
        top_n: Pool candidates scored per molecule.
        mass_offset_ppm: Instrument precursor offset, as in the generators.
    """

    def __init__(
        self,
        index: LibraryIndex,
        representatives: Representatives,
        weight: float = 1.0,
        window_da: float = 200.0,
        n_analogs: int = 100,
        sim_power: float = 4.0,
        top_n: int = 200,
        mass_offset_ppm: float = 0.0,
    ) -> None:
        self.index = index
        self.reps = representatives
        self.weight = weight
        self.window_da = window_da
        self.n_analogs = n_analogs
        self.sim_power = sim_power
        self.top_n = top_n
        self.mass_offset_ppm = mass_offset_ppm

    def analogues(self, query: MoleculeQuery) -> dict[int, float]:
        """Best similarity per training structure (index row) over the query's spectra, top ``n_analogs``."""
        best: dict[int, float] = {}
        for spectrum in query.spectra:
            adduct = TEST_ADDUCTS.get(spectrum.adduct)
            reps = self.reps.spectra.get(spectrum.ionization_mode)
            if adduct is None or reps is None or reps.size == 0:
                continue
            mass = adduct.neutral_mass(spectrum.precursor_mz) / (1.0 + self.mass_offset_ppm * 1e-6)
            rep_mass = self.reps.masses[spectrum.ionization_mode]
            lo = np.searchsorted(rep_mass, mass - self.window_da)
            hi = np.searchsorted(rep_mass, mass + self.window_da, "right")
            if hi <= lo:
                continue
            ids = reps[lo:hi]
            q_mz, q_int = clean_peaks(spectrum.mz, spectrum.intensity, spectrum.precursor_mz, self.index.cleaning)
            ref_mz, ref_int, owner = self.index.peaks_of(ids)
            direct, _ = cosine_many(q_mz, q_int, ref_mz, ref_int, owner, ids.size)
            shift = (mass - rep_mass[lo:hi])[owner]
            shifted, _ = cosine_many(q_mz, q_int, ref_mz + shift, ref_int, owner, ids.size)
            sims = np.maximum(direct, shifted)
            for sid, sim in zip(self.index.spec_structure[ids].tolist(), sims.tolist(), strict=True):
                if sim > best.get(sid, 0.0):
                    best[sid] = sim
        top = sorted(best.items(), key=lambda kv: -kv[1])[: self.n_analogs]
        return dict(top)

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates; the best pool candidates rescored by their analogue score."""
        analogues = [(fingerprint(self.index.smiles[sid]), sim) for sid, sim in self.analogues(query).items()]
        analogues = [(fp, sim) for fp, sim in analogues if fp is not None]
        if not analogues:
            return candidates
        fps = [fp for fp, _ in analogues]
        weights = np.array([sim for _, sim in analogues]) ** self.sim_power
        pool = sorted((i for i, c in enumerate(candidates) if c.source == "pool"), key=lambda i: -candidates[i].score)
        out = list(candidates)
        for i in pool[: self.top_n]:
            c = candidates[i]
            fp = fingerprint(c.smiles)
            if fp is None:
                continue
            tanimoto = np.array(DataStructs.BulkTanimotoSimilarity(fp, fps))
            score = float((tanimoto * weights).max())
            features = {**c.features, "analog_score": score, "analog_best_tanimoto": float(tanimoto.max())}
            out[i] = replace(c, score=c.score + self.weight * score, features=features)
        return out
