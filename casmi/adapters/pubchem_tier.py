"""PubChem tier: 105,875,489 PubChem structures sorted by neutral mass, with documentation counts (class 2).

Data: the public Kaggle dataset ``dmitriigluzdov/casmi26-pubchem-popularity-prior`` (card licence "other": the source
licences apply, non-commercial with attribution; its ``casmi26-pubchem-tier/`` folder copies
``ahmedberatozer/casmi26-pubchem-tier``). Only plain numeric NumPy arrays are read, memory-mapped and with
``allow_pickle=False``; the dataset's Python helpers are not used. Locally the files sit in
``data/external/pubchem-tier/`` (one flat folder); on Kaggle the dataset mount keeps the tier in a subfolder, so files
are found by name under the root.

Documentation, as the dataset defines it: ln(1 + substance records) + ln(1 + PubMed articles). Public pipelines found
that among PubChem structures of one mass the answer is often the best documented, and that removing PubChem-only
candidates cost their LB 0.464 -> 0.409.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from casmi.application.ports import StructureKeyer, StructureScorer
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery

DEFAULT_DIR = Path("data/external/pubchem-tier")
FILES = ("pc_mass", "pc_off", "pc_smiles", "pc_lsid", "pc_lpmid", "pc_np", "pc_ik14")
COCONUT_BIT, LOTUS_BIT, NPATLAS_BIT = 1, 2, 4


def _find(root: Path, name: str) -> Path:
    """``root/name.npy``, or the single match below ``root`` (the Kaggle mount nests the tier in a subfolder)."""
    direct = root / f"{name}.npy"
    if direct.exists():
        return direct
    hits = sorted(root.rglob(f"{name}.npy"))
    if not hits:
        raise FileNotFoundError(f"{name}.npy under {root}")
    return hits[0]


@dataclass(frozen=True, slots=True)
class PubChemTier:
    """Memory-mapped tier arrays (row-aligned, sorted by neutral monoisotopic mass)."""

    mass: np.ndarray
    offsets: np.ndarray
    smiles_bytes: np.ndarray
    documentation: tuple[np.ndarray, np.ndarray]
    np_bits: np.ndarray
    ik14: np.ndarray

    @classmethod
    def load(cls, root: str | Path = DEFAULT_DIR) -> PubChemTier:
        """Open the arrays under ``root`` without reading them into memory."""
        a = {name: np.load(_find(Path(root), name), mmap_mode="r", allow_pickle=False) for name in FILES}
        return cls(a["pc_mass"], a["pc_off"], a["pc_smiles"], (a["pc_lsid"], a["pc_lpmid"]), a["pc_np"], a["pc_ik14"])

    def __len__(self) -> int:
        return len(self.mass)

    def window(self, mass: float, ppm: float) -> tuple[int, int]:
        """Row range within ``ppm`` of ``mass``."""
        half = mass * ppm * 1e-6
        return int(np.searchsorted(self.mass, mass - half)), int(np.searchsorted(self.mass, mass + half, "right"))

    def popularity(self, rows: np.ndarray) -> np.ndarray:
        """ln(1 + substances) + ln(1 + PubMed articles) of each row."""
        lsid, lpmid = self.documentation
        return lsid[rows].astype(np.float64) + lpmid[rows].astype(np.float64)

    def smiles(self, row: int) -> str:
        """Stereo-free SMILES of a row."""
        return bytes(self.smiles_bytes[self.offsets[row] : self.offsets[row + 1]]).decode()

    def keys(self, rows: np.ndarray) -> list[str]:
        """Standard InChIKey first blocks of the rows (the metric key differs for some tautomers)."""
        return [k.decode() for k in self.ik14[rows]]


@dataclass(frozen=True, slots=True)
class TierConfig:
    """Tier retrieval: window and instrument offset (ppm), shortlist size, prior weights.

    Attributes:
        ppm: Half-width of the neutral-mass window.
        mass_offset_ppm: Instrument precursor offset removed before the window (as the pool's).
        top_n: Candidates kept per molecule, best documented first.
        popularity: Prior weight per unit of documentation (the candidate's first-pass score).
        mass_error: Prior penalty per ppm of mass error.
        fp_top_n: With a structure scorer, also the best rows by its score outside the documentation shortlist
            (0 = off).
    """

    ppm: float = 7.0
    mass_offset_ppm: float = 1.5
    top_n: int = 100
    popularity: float = 0.1
    mass_error: float = 0.05
    fp_top_n: int = 0


class TierGenerator:
    """``CandidateGenerator`` over the tier: the best-documented structures in the query's mass windows.

    Candidates carry the pool's feature names (``source = "pool"``), so the fragment, analogue and fingerprint
    scorers and a ranker trained on pool candidates treat them like PubChemLite candidates; ``tier_popularity`` and
    ``tier_np_bits`` are added for priors that run after the ranker.

    Args:
        tier: The tier arrays.
        keyer: Metric keyer for the shortlisted structures.
        config: Window, shortlist and prior.
        skip_keys: Keys another generator already proposes (the candidate pool); rows with these standard keys are
            not proposed again.
        scorer: Scores window rows by the spectrum (the A5 fingerprint model). With it and ``config.fp_top_n`` > 0,
            the generator also proposes the best-scored rows outside the documentation shortlist, and every tier
            candidate carries ``fp_ll`` and its window ranks ``tier_fp_rank`` and ``tier_doc_rank``.
    """

    source = "pool"

    def __init__(
        self,
        tier: PubChemTier,
        keyer: StructureKeyer,
        config: TierConfig = TierConfig(),
        skip_keys: Collection[str] = (),
        scorer: StructureScorer | None = None,
    ) -> None:
        self.tier = tier
        self.keyer = keyer
        self.config = config
        self.skip = set(skip_keys)
        self.scorer = scorer

    def rows(self, query: MoleculeQuery) -> dict[int, float]:
        """Tier rows in the window of any of the query's spectra, with their smallest mass error (ppm)."""
        errors: dict[int, float] = {}
        for spectrum in query.spectra:
            adduct = TEST_ADDUCTS.get(spectrum.adduct)
            if adduct is None:
                continue
            mass = adduct.neutral_mass(spectrum.precursor_mz) / (1.0 + self.config.mass_offset_ppm * 1e-6)
            start, stop = self.tier.window(mass, self.config.ppm)
            if stop <= start:
                continue
            rows = np.arange(start, stop)
            err = np.abs(np.asarray(self.tier.mass[start:stop]) - mass) / mass * 1e6
            for r, e in zip(rows.tolist(), err.tolist(), strict=True):
                if e < errors.get(r, math.inf):
                    errors[r] = e
        return errors

    def generate(self, query: MoleculeQuery) -> list[Candidate]:
        """Up to ``top_n`` tier structures, best documented first, plus the scorer's best ``fp_top_n`` of the rest.

        Skipped keys are left out of both shortlists.
        """
        errors = self.rows(query)
        if not errors:
            return []
        rows = np.fromiter(errors, dtype=np.int64, count=len(errors))
        keys = self.tier.keys(rows)
        keep = np.array([k not in self.skip for k in keys])
        rows = rows[keep]
        if rows.size == 0:
            return []
        c = self.config
        pop = self.tier.popularity(rows)
        err = np.array([errors[r] for r in rows.tolist()])
        doc_order = np.lexsort((err, -pop))
        chosen = doc_order[: c.top_n].tolist()
        fp = doc_rank = fp_rank = None
        if self.scorer is not None and c.fp_top_n > 0:
            fp = np.asarray(self.scorer.scores(query, [self.tier.smiles(int(r)) for r in rows.tolist()]), dtype=float)
            fp_order = np.lexsort((err, -fp))
            outside = np.ones(rows.size, dtype=bool)
            outside[chosen] = False
            chosen += [i for i in fp_order.tolist() if outside[i] and np.isfinite(fp[i])][: c.fp_top_n]
            doc_rank, fp_rank = _ranks(doc_order), _ranks(fp_order)
        out = []
        for i in chosen:
            row = int(rows[i])
            smiles = self.tier.smiles(row)
            key = self.keyer.key(smiles)
            if key is None or key in self.skip:
                continue
            bits = int(self.tier.np_bits[row])
            features = {
                "pool_mass_error_ppm": float(err[i]),
                "pool_np_likeness": 0.0,
                "pool_annotation_level": 0.0,
                "pool_n_entries": 0.0,
                "pool_in_coconut": float(bits & COCONUT_BIT > 0),
                "pool_n_train_spectra": 0.0,
                "tier_popularity": float(pop[i]),
                "tier_np_bits": float(bits),
            }
            if fp is not None and doc_rank is not None and fp_rank is not None:
                features["tier_doc_rank"] = float(doc_rank[i])
                features["tier_fp_rank"] = float(fp_rank[i])
                if np.isfinite(fp[i]):
                    features["fp_ll"] = float(fp[i])
            score = c.popularity * float(pop[i]) - c.mass_error * float(err[i])
            out.append(Candidate(smiles, key, score, self.source, features))
        return out


def _ranks(order: np.ndarray) -> np.ndarray:
    """1-based rank of each position, given the positions sorted best first."""
    ranks = np.empty(order.size, dtype=np.int64)
    ranks[order] = np.arange(1, order.size + 1)
    return ranks


class TierAnnotator:
    """``CandidateRanker`` that gives every candidate found in the tier its ``tier_popularity`` and ``tier_np_bits``.

    Lookup is by key among the rows of the query's mass windows, so library and pool candidates get the same
    documentation measure as tier candidates and a ranks 2-25 prior can compare them. Candidates not in the tier keep
    no such feature (read as 0).
    """

    def __init__(self, generator: TierGenerator) -> None:
        self.generator = generator

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates, with the tier features where the key is found."""
        errors = self.generator.rows(query)
        if not errors:
            return candidates
        tier = self.generator.tier
        rows = np.fromiter(errors, dtype=np.int64, count=len(errors))
        pop = tier.popularity(rows)
        found: dict[str, tuple[float, float]] = {}
        for key, p, bits in zip(tier.keys(rows), pop.tolist(), tier.np_bits[rows].tolist(), strict=True):
            if p >= found.get(key, (-1.0, 0.0))[0]:
                found[key] = (p, float(bits))
        out = []
        for c in candidates:
            hit = found.get(c.key) if c.key is not None else None
            if hit is None or "tier_popularity" in c.features:
                out.append(c)
            else:
                out.append(replace(c, features={**c.features, "tier_popularity": hit[0], "tier_np_bits": hit[1]}))
        return out
