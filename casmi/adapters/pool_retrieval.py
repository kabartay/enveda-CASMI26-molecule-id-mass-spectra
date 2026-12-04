"""Retrieval from a structure pool (class 2): every pool structure in the query's mass window.

The pool is COCONUT plus the training structures, one entry per metric key, sorted by monoisotopic
mass. A query spectrum's precursor and adduct give a neutral mass; every pool structure within the ppm
window is a candidate, scored by a prior that uses no spectra (measured in a training library,
NP-likeness, COCONUT curation, number of COCONUT entries, mass error). Ranking retrieved candidates by
their spectra is a later change.

``TieredRanker`` merges retrieval with library search: library matches above the cosine floor first,
then pool candidates by prior, then library mass-only fallbacks.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from casmi.adapters.library_index import LibraryIndex
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery


@dataclass(frozen=True, slots=True)
class CandidatePool:
    """Structures that can be proposed, sorted by monoisotopic mass (parallel arrays)."""

    keys: list[str]
    smiles: list[str]
    mass: np.ndarray
    np_likeness: np.ndarray
    annotation_level: np.ndarray
    n_entries: np.ndarray
    in_coconut: np.ndarray
    n_train_spectra: np.ndarray
    popularity: np.ndarray | None = None
    annotation_types: np.ndarray | None = None
    in_pubchemlite: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.keys)

    @classmethod
    def build(
        cls, coconut: pl.DataFrame | None, index: LibraryIndex | None, pubchemlite: pl.DataFrame | None = None
    ) -> CandidatePool:
        """Union of a COCONUT cache table, the structures of a library index and PubChemLite, one row per key.

        A key in several keeps the training SMILES and mass, and every source's annotations. Popularity
        is log(1 + PubMed count) + log(1 + patent count) from PubChemLite (0 elsewhere).
        """
        parts = []
        if pubchemlite is not None:
            parts.append(
                pubchemlite.select(
                    "key",
                    "smiles",
                    pl.col("monoisotopic_mass").alias("mass"),
                    pl.lit(0.0).alias("np_likeness"),
                    pl.lit(0.0).alias("annotation_level"),
                    pl.lit(0.0).alias("n_entries"),
                    pl.lit(False).alias("in_coconut"),
                    pl.lit(0.0).alias("n_train_spectra"),
                    (pl.col("pubmed_count").log1p() + pl.col("patent_count").log1p()).alias("popularity"),
                    pl.col("annotation_types").cast(pl.Float64),
                    pl.lit(True).alias("in_pubchemlite"),
                )
            )
        if coconut is not None:
            parts.append(
                coconut.select(
                    "key",
                    "smiles",
                    pl.col("monoisotopic_mass").alias("mass"),
                    pl.col("np_likeness").fill_null(0.0),
                    pl.col("annotation_level").fill_null(0).cast(pl.Float64),
                    pl.col("n_entries").cast(pl.Float64),
                    pl.lit(True).alias("in_coconut"),
                    pl.lit(0.0).alias("n_train_spectra"),
                )
            )
        if index is not None:
            counts = np.bincount(index.spec_structure, minlength=len(index.keys)).astype(float)
            parts.append(
                pl.DataFrame(
                    {
                        "key": index.keys,
                        "smiles": index.smiles,
                        "mass": index.structure_mass.astype(float),
                        "np_likeness": 0.0,
                        "annotation_level": 0.0,
                        "n_entries": 0.0,
                        "in_coconut": False,
                        "n_train_spectra": counts,
                    }
                ).filter(pl.col("mass").is_finite())
            )
        table = (
            pl.concat(parts, how="diagonal_relaxed")
            .with_columns(
                *([pl.col("popularity", "annotation_types").fill_null(0.0)] if pubchemlite is not None else [])
            )
            .group_by("key")
            .agg(
                pl.col("smiles").sort_by("n_train_spectra", descending=True).first(),
                pl.col("mass").sort_by("n_train_spectra", descending=True).first(),
                pl.col("np_likeness", "annotation_level", "n_entries", "n_train_spectra").max(),
                pl.col("in_coconut").any(),
                *(
                    [pl.col("popularity", "annotation_types").max(), pl.col("in_pubchemlite").fill_null(False).any()]
                    if pubchemlite is not None
                    else []
                ),
            )
            .sort("mass", "key")
        )
        extra = (
            {
                "popularity": table["popularity"].to_numpy(),
                "annotation_types": table["annotation_types"].to_numpy(),
                "in_pubchemlite": table["in_pubchemlite"].to_numpy(),
            }
            if pubchemlite is not None
            else {}
        )
        return cls(
            keys=table["key"].to_list(),
            smiles=table["smiles"].to_list(),
            mass=table["mass"].to_numpy(),
            np_likeness=table["np_likeness"].to_numpy(),
            annotation_level=table["annotation_level"].to_numpy(),
            n_entries=table["n_entries"].to_numpy(),
            in_coconut=table["in_coconut"].to_numpy(),
            n_train_spectra=table["n_train_spectra"].to_numpy(),
            **extra,
        )

    def window(self, mass: float, ppm: float) -> tuple[int, int]:
        """Index range of pool structures within ``ppm`` of ``mass``."""
        half = mass * ppm * 1e-6
        return int(np.searchsorted(self.mass, mass - half)), int(np.searchsorted(self.mass, mass + half, "right"))


@dataclass(frozen=True, slots=True)
class PriorWeights:
    """Hand-set weights of the spectrum-free prior (compared under the adoption rule before tuning).

    Attributes:
        measured: Bonus for a structure with spectra in a training library (common compounds).
        np_likeness: Per unit of COCONUT NP-likeness (clipped to [-3, 3]).
        annotation: Per COCONUT curation level (0-5), divided by 5.
        entries: Per log(1 + number of COCONUT entries sharing the key).
        mass_error: Penalty per ppm of mass error.
        popularity: Per unit of log(1 + PubMed) + log(1 + patents) (PubChemLite; A8).
    """

    measured: float = 1.0
    np_likeness: float = 0.1
    annotation: float = 0.3
    entries: float = 0.2
    mass_error: float = 0.05
    popularity: float = 0.0


@dataclass(frozen=True, slots=True)
class PoolRetrievalConfig:
    """Pool retrieval settings: window half-width and instrument offset (ppm), prior weights, list length."""

    ppm: float = 10.0
    mass_offset_ppm: float = 0.0
    weights: PriorWeights = PriorWeights()
    max_candidates: int = 100


class PoolRetrievalGenerator:
    """``CandidateGenerator`` over a ``CandidatePool``.

    Args:
        pool: The structures to propose from.
        config: Window, prior weights and list length.
        hidden_keys: Keys held out for validation. They lose their training spectra (so the
            ``measured`` prior and the training-only entries go); a hidden key still in COCONUT stays
            proposable, as a class-2 test molecule would be.
        excluded_keys: Keys never proposed, whatever source holds them: validation answers made to look like
            test molecules outside the pool, which only a further generator (the PubChem tier) can propose.
    """

    source = "pool"

    def __init__(
        self,
        pool: CandidatePool,
        config: PoolRetrievalConfig = PoolRetrievalConfig(),
        hidden_keys: Collection[str] = (),
        excluded_keys: Collection[str] = (),
    ) -> None:
        self.pool = pool
        self.config = config
        hidden = set(hidden_keys)
        self.n_train = pool.n_train_spectra.copy()
        if hidden:
            mask = np.fromiter((k in hidden for k in pool.keys), bool, len(pool))
            self.n_train[mask] = 0.0
        external = pool.in_coconut if pool.in_pubchemlite is None else pool.in_coconut | pool.in_pubchemlite
        self.proposable = external | (self.n_train > 0)
        if excluded_keys:
            excluded = set(excluded_keys)
            self.proposable &= ~np.fromiter((k in excluded for k in pool.keys), bool, len(pool))

    def prior(self, i: int, mass_error_ppm: float) -> float:
        """Spectrum-free score of pool entry ``i`` at the given mass error."""
        w, p = self.config.weights, self.pool
        return (
            w.measured * float(self.n_train[i] > 0)
            + w.np_likeness * float(np.clip(p.np_likeness[i], -3.0, 3.0))
            + w.annotation * float(p.annotation_level[i]) / 5.0
            + w.entries * math.log1p(float(p.n_entries[i]))
            - w.mass_error * mass_error_ppm
            + (w.popularity * float(p.popularity[i]) if p.popularity is not None else 0.0)
        )

    def generate(self, query: MoleculeQuery) -> list[Candidate]:
        """Pool structures in the mass window of any of the query's spectra, best prior first."""
        errors: dict[int, float] = {}
        for spectrum in query.spectra:
            adduct = TEST_ADDUCTS.get(spectrum.adduct)
            if adduct is None:
                continue
            mass = adduct.neutral_mass(spectrum.precursor_mz) / (1.0 + self.config.mass_offset_ppm * 1e-6)
            start, stop = self.pool.window(mass, self.config.ppm)
            for i in range(start, stop):
                if self.proposable[i]:
                    err = abs(self.pool.mass[i] - mass) / mass * 1e6
                    errors[i] = min(errors.get(i, math.inf), err)
        candidates = []
        for i, err in errors.items():
            p = self.pool
            features = {
                "pool_mass_error_ppm": err,
                "pool_np_likeness": float(p.np_likeness[i]),
                "pool_annotation_level": float(p.annotation_level[i]),
                "pool_n_entries": float(p.n_entries[i]),
                "pool_in_coconut": float(p.in_coconut[i]),
                "pool_n_train_spectra": float(self.n_train[i]),
            }
            if p.popularity is not None:
                features["pool_popularity"] = float(p.popularity[i])
                features["pool_annotation_types"] = float(p.annotation_types[i])
                features["pool_in_pubchemlite"] = float(p.in_pubchemlite[i])
            candidates.append(Candidate(p.smiles[i], p.keys[i], self.prior(i, err), self.source, features))
        candidates.sort(key=lambda c: -c.score)
        return candidates[: self.config.max_candidates]


class TieredRanker:
    """``CandidateRanker`` that merges library search and pool retrieval in three tiers.

    Library matches (at least one reference above the cosine floor) keep their score plus a large
    offset; pool candidates keep their prior; library mass-only fallbacks go below both. Duplicates of
    a key are then collapsed by ``top_k``, which keeps the highest tier.
    """

    LIBRARY_MATCH = 100.0
    FALLBACK = -100.0

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates with tiered scores."""
        out = []
        for c in candidates:
            if c.source == "library":
                matched = c.features.get("library_n_matching_refs", 0.0) > 0
                out.append(replace(c, score=c.score + (self.LIBRARY_MATCH if matched else self.FALLBACK)))
            else:
                out.append(c)
        return out
