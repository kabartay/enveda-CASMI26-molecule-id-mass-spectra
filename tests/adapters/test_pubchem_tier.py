"""PubChem tier: window, documentation order, skipped keys and annotation, on a four-row synthetic tier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from casmi.adapters.pubchem_tier import PubChemTier, TierAnnotator, TierConfig, TierGenerator
from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery, Spectrum

PROTON = 1.007276
ROWS = [  # (smiles, neutral mass, lsid, lpmid, np bits)
    ("CCO", 46.0, 1.0, 0.0, 0),
    ("OCC", 100.0, 1.0, 1.0, 0),  # same mass as the next rows, documentation 2
    ("CCCO", 100.0001, 5.0, 3.0, 1),  # documentation 8, COCONUT
    ("CCCCO", 100.0002, 0.5, 0.0, 2),  # documentation 0.5
]


class FakeKeyer:
    """Uses the SMILES itself as the key."""

    def key(self, smiles: str) -> str | None:
        return smiles


@pytest.fixture
def tier(tmp_path: Path) -> PubChemTier:
    nested = tmp_path / "casmi26-pubchem-tier"  # the Kaggle layout keeps mass and SMILES in a subfolder
    nested.mkdir()
    smiles = [r[0].encode() for r in ROWS]
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in smiles])]).astype(np.int64)
    np.save(nested / "pc_mass.npy", np.array([r[1] for r in ROWS]))
    np.save(nested / "pc_off.npy", offsets)
    np.save(nested / "pc_smiles.npy", np.frombuffer(b"".join(smiles), dtype=np.uint8))
    np.save(tmp_path / "pc_lsid.npy", np.array([r[2] for r in ROWS], dtype=np.float16))
    np.save(tmp_path / "pc_lpmid.npy", np.array([r[3] for r in ROWS], dtype=np.float16))
    np.save(tmp_path / "pc_np.npy", np.array([r[4] for r in ROWS], dtype=np.uint8))
    np.save(tmp_path / "pc_ik14.npy", np.array([r[0] for r in ROWS], dtype="S14"))
    return PubChemTier.load(tmp_path)


def _query(neutral: float) -> MoleculeQuery:
    spectrum = Spectrum("s", np.array([50.0]), np.array([1.0]), neutral + PROTON, "[M+H]+", "positive")
    return MoleculeQuery("q", (spectrum,))


def test_load_and_read(tier: PubChemTier) -> None:
    assert len(tier) == 4
    assert tier.smiles(2) == "CCCO"
    assert tier.window(100.0, 5.0) == (1, 4)
    assert tier.popularity(np.array([2])).tolist() == [8.0]


def test_best_documented_first_and_top_n(tier: PubChemTier) -> None:
    gen = TierGenerator(tier, FakeKeyer(), TierConfig(ppm=5.0, mass_offset_ppm=0.0, top_n=2))
    cands = gen.generate(_query(100.0001))
    assert [c.smiles for c in cands] == ["CCCO", "OCC"]
    assert cands[0].source == "pool"
    assert cands[0].features["tier_popularity"] == 8.0
    assert cands[0].features["pool_in_coconut"] == 1.0


def test_skipped_keys_are_not_proposed(tier: PubChemTier) -> None:
    gen = TierGenerator(tier, FakeKeyer(), TierConfig(ppm=5.0, mass_offset_ppm=0.0), skip_keys={"CCCO"})
    assert [c.smiles for c in gen.generate(_query(100.0001))] == ["OCC", "CCCCO"]


def test_outside_window_and_unknown_adduct(tier: PubChemTier) -> None:
    gen = TierGenerator(tier, FakeKeyer(), TierConfig(ppm=5.0, mass_offset_ppm=0.0))
    assert gen.generate(_query(300.0)) == []
    odd = MoleculeQuery("q", (Spectrum("s", np.array([50.0]), np.array([1.0]), 101.0, "[M+X]+", "positive"),))
    assert gen.generate(odd) == []


def test_annotator_adds_tier_features(tier: PubChemTier) -> None:
    gen = TierGenerator(tier, FakeKeyer(), TierConfig(ppm=5.0, mass_offset_ppm=0.0))
    cands = [Candidate("CCCO", "CCCO", 1.0, "library", {}), Candidate("X", "X", 0.5, "pool", {})]
    out = TierAnnotator(gen).rank(_query(100.0001), cands)
    assert out[0].features == {"tier_popularity": 8.0, "tier_np_bits": 1.0}
    assert out[1].features == {}
