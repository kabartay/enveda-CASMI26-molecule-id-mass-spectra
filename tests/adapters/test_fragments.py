"""Fragment explanation on small molecules with hand-checked pieces."""

from __future__ import annotations

import numpy as np
import pytest

from casmi.adapters.fragments import H_MASS, PROTON, explained_intensity, fragment_masses

C, OX = 12.0, 15.99491461956


def test_ethanol_single_cuts() -> None:
    masses = fragment_masses("CCO")
    ch3, ch2oh = C + 3 * H_MASS, C + 2 * H_MASS + OX + H_MASS
    whole = 2 * C + 6 * H_MASS + OX
    for expected in (whole, ch3, ch2oh, C + 3 * H_MASS + C + 2 * H_MASS, OX + H_MASS):
        assert min(abs(m - expected) for m in masses) < 1e-5


def test_ring_needs_two_cuts() -> None:
    masses = fragment_masses("C1CCCCC1")  # cyclohexane: no bridges, pieces only from ring-bond pairs
    assert len(masses) > 1
    assert min(abs(m - (2 * C + 4 * H_MASS)) for m in masses) < 1e-5  # C2H4 piece


def test_unparsable_gives_nothing() -> None:
    assert fragment_masses("not-a-smiles") == ()


def test_explained_intensity_counts_matching_peaks() -> None:
    masses = fragment_masses("CCO")
    whole = 2 * C + 6 * H_MASS + OX
    mz = np.array([C + 3 * H_MASS + PROTON, whole + PROTON, 77.777])
    intensity = np.array([1.0, 1.0, 1.0])
    assert explained_intensity(masses, mz, intensity, positive=True) == pytest.approx(2 / 3)
    assert explained_intensity(masses, mz - 2 * PROTON, intensity, positive=False) == pytest.approx(2 / 3)
    assert explained_intensity((), mz, intensity, positive=True) == 0.0


def test_fragment_scorer_lifts_the_explaining_candidate() -> None:
    from casmi.adapters.fragments import FragmentScorer
    from casmi.domain.candidates import Candidate
    from casmi.domain.spectrum import MoleculeQuery, Spectrum

    whole = 2 * C + 6 * H_MASS + OX
    peaks = np.array([C + 3 * H_MASS + PROTON, C + 2 * H_MASS + OX + H_MASS + PROTON])
    query = MoleculeQuery("q", (Spectrum("s", peaks, np.array([1.0, 1.0]), whole + PROTON, "[M+H]+", "positive"),))
    ethanol = Candidate("CCO", "K1", 0.0, "pool")
    ether = Candidate("CCCC", "K2", 0.1, "pool")  # butane: pieces explain CH3 but not CH2OH
    library = Candidate("CCO", "K1", 5.0, "library")
    out = {c.key + c.source: c for c in FragmentScorer().rank(query, [ethanol, ether, library])}
    assert out["K1pool"].features["frag_explained"] > out["K2pool"].features["frag_explained"]
    assert out["K1pool"].score > out["K2pool"].score
    assert out["K1library"].score == 5.0 and "frag_explained" not in out["K1library"].features
