"""Analogue propagation on a hand-built library of real SMILES."""

from __future__ import annotations

import numpy as np
import pytest

from casmi.adapters.analogs import AnalogScorer, Representatives, fingerprint
from casmi.adapters.library_index import LibraryIndex
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery, ReferenceSpectrum, Spectrum, Structure

H = TEST_ADDUCTS["[M+H]+"]
# Analogue in the library: methyl ester of the query's acid (same scaffold, +14.016 Da).
ANALOG = ("COC(=O)c1ccc(O)c(OC)c1", "ANALOG", 182.0579)
UNRELATED = ("CCCCCCCCCCCCCCCC(=O)O", "UNREL", 256.2402)
QUERY_MASS = 168.0423  # vanillic acid
FRAGS = [100.0, 125.0, 151.0]


def _ref(sid: str, smiles: str, key: str, mass: float, peaks: list[float], n_extra: int = 0) -> ReferenceSpectrum:
    mz = np.array(sorted(peaks + [300.0 + i for i in range(n_extra)]))
    spectrum = Spectrum(sid, mz, np.linspace(1.0, 0.5, mz.size), H.ion_mz(mass), "[M+H]+", "positive")
    return ReferenceSpectrum(spectrum, Structure(smiles, key, None, mass), "gnps")


REFERENCES = [
    _ref("a1", *ANALOG, FRAGS),  # same fragments: retained-core analogue
    _ref("a2", *ANALOG, [90.0], n_extra=0),  # poorer spectrum of the same structure
    _ref("u1", *UNRELATED, [57.0, 71.0]),
]


@pytest.fixture(scope="module")
def index() -> LibraryIndex:
    return LibraryIndex.build(REFERENCES)


def _query() -> MoleculeQuery:
    s = Spectrum("q", np.array(FRAGS), np.linspace(1.0, 0.5, 3), H.ion_mz(QUERY_MASS), "[M+H]+", "positive")
    return MoleculeQuery("q", (s,))


def test_representative_is_richest_allowed_spectrum(index: LibraryIndex) -> None:
    reps = Representatives.build(index)
    analog = index.keys.index("ANALOG")
    chosen = [i for i in reps.spectra["positive"] if index.spec_structure[i] == analog]
    assert len(chosen) == 1
    assert np.diff(index.peak_offsets)[chosen[0]] == 3


def test_masked_structures_are_not_analogues(index: LibraryIndex) -> None:
    allowed = index.spec_structure != index.keys.index("ANALOG")
    scorer = AnalogScorer(index, Representatives.build(index, allowed))
    assert index.keys.index("ANALOG") not in scorer.analogues(_query())


def test_related_candidate_gains_more(index: LibraryIndex) -> None:
    scorer = AnalogScorer(index, Representatives.build(index))
    sims = scorer.analogues(_query())
    assert sims[index.keys.index("ANALOG")] == pytest.approx(1.0, abs=1e-6)
    related = Candidate("OC(=O)c1ccc(O)c(OC)c1", "VAN", 0.0, "pool")  # vanillic acid
    other = Candidate("OC(=O)c1ccccc1OCCO", "OTHER", 0.0, "pool")
    out = {c.key: c for c in scorer.rank(_query(), [related, other])}
    assert out["VAN"].features["analog_score"] > out["OTHER"].features["analog_score"]
    assert out["VAN"].score > out["OTHER"].score


def test_fingerprint_of_unparsable_is_none() -> None:
    assert fingerprint("not-a-smiles") is None
