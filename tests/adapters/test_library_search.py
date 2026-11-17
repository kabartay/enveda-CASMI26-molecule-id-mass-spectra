"""Library index and library-search generator on a hand-built library."""

from __future__ import annotations

import numpy as np
import pytest

from casmi.adapters.library_index import LibraryIndex
from casmi.adapters.library_search import LibrarySearchConfig, LibrarySearchGenerator
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.folds import fold_of
from casmi.domain.spectrum import MoleculeQuery, ReferenceSpectrum, Spectrum, Structure

H = TEST_ADDUCTS["[M+H]+"]
ISOMER_MASS = 300.1
OTHER_MASS = 450.2


def _spectrum(sid: str, mass: float, peaks: list[float], mode: str = "positive", adduct: str = "[M+H]+") -> Spectrum:
    a = TEST_ADDUCTS[adduct]
    return Spectrum(sid, np.array(peaks), np.linspace(1.0, 0.5, len(peaks)), a.ion_mz(mass), adduct, mode)


def _ref(
    sid: str, key: str, mass: float, peaks: list[float], library: str = "gnps", mode: str = "positive"
) -> ReferenceSpectrum:
    adduct = "[M+H]+" if mode == "positive" else "[M-H]-"
    return ReferenceSpectrum(
        _spectrum(sid, mass, peaks, mode, adduct), Structure(f"smiles-{key}", key, None, mass), library
    )


# Three isomers (same mass) with distinct fragments, one heavier structure, one negative-mode reference.
REFERENCES = [
    _ref("a1", "AAAA", ISOMER_MASS, [100.0, 150.0, 200.0]),
    _ref("a2", "AAAA", ISOMER_MASS, [100.0, 150.0, 201.0], library="enveda-np-examples"),
    _ref("b1", "BBBB", ISOMER_MASS, [110.0, 160.0, 210.0]),
    _ref("b2", "BBBB", ISOMER_MASS, [110.0, 161.0]),
    _ref("b3", "BBBB", ISOMER_MASS, [112.0, 162.0]),
    _ref("c1", "CCCC", ISOMER_MASS, [120.0, 170.0]),
    _ref("d1", "DDDD", OTHER_MASS, [100.0, 150.0, 200.0]),
    _ref("n1", "AAAA", ISOMER_MASS, [100.0, 150.0, 200.0], mode="negative"),
]


@pytest.fixture(scope="module")
def index() -> LibraryIndex:
    return LibraryIndex.build(REFERENCES)


def test_index_sorts_by_mode_then_mass(index: LibraryIndex) -> None:
    assert index.n_spectra == 8
    assert len(index.keys) == 4
    start, stop = index.mode_bounds["positive"]
    assert stop - start == 7
    assert np.all(np.diff(index.spec_mass[start:stop]) >= 0)
    assert index.mode_bounds["negative"] == (7, 8)


def test_window_selects_isomers_only(index: LibraryIndex) -> None:
    start, stop = index.window("positive", ISOMER_MASS * (1 + 5e-6), ppm=10)
    keys = {index.keys[s] for s in index.spec_structure[start:stop]}
    assert keys == {"AAAA", "BBBB", "CCCC"}
    assert (
        index.window("positive", ISOMER_MASS * (1 + 50e-6), ppm=10)[1]
        - index.window("positive", ISOMER_MASS * (1 + 50e-6), ppm=10)[0]
        == 0
    )


def test_peaks_of_returns_owned_peaks(index: LibraryIndex) -> None:
    ids = np.array([0, 2])
    mz, _, owner = index.peaks_of(ids)
    for pos, sid in enumerate(ids):
        lo, hi = index.peak_offsets[sid], index.peak_offsets[sid + 1]
        np.testing.assert_array_equal(mz[owner == pos], index.peak_mz[lo:hi])


def test_save_load_roundtrip(index: LibraryIndex, tmp_path) -> None:
    index.save(tmp_path / "idx")
    loaded = LibraryIndex.load(tmp_path / "idx")
    assert loaded.keys == index.keys and loaded.smiles == index.smiles
    assert loaded.mode_bounds == index.mode_bounds and loaded.cleaning == index.cleaning
    np.testing.assert_array_equal(loaded.peak_mz, index.peak_mz)
    np.testing.assert_array_equal(loaded.spec_structure, index.spec_structure)


def test_identical_spectrum_ranks_its_structure_first(index: LibraryIndex) -> None:
    query = MoleculeQuery("q", (_spectrum("q1", ISOMER_MASS, [110.0, 160.0, 210.0]),))
    ranked = LibrarySearchGenerator(index).generate(query)
    assert ranked[0].key == "BBBB"
    assert ranked[0].features["library_cosine"] == pytest.approx(1.0)
    assert {c.key for c in ranked} == {"AAAA", "BBBB", "CCCC"}  # DDDD is outside the mass window


def test_no_peak_overlap_falls_back_to_most_measured(index: LibraryIndex) -> None:
    query = MoleculeQuery("q", (_spectrum("q1", ISOMER_MASS, [55.0, 77.0]),))
    ranked = LibrarySearchGenerator(index).generate(query)
    assert [c.key for c in ranked] == ["BBBB", "AAAA", "CCCC"]  # 3, 2 and 1 reference spectra
    assert all(c.score < 0 for c in ranked)


def test_unknown_adduct_and_mode_give_nothing(index: LibraryIndex) -> None:
    odd = Spectrum("q1", np.array([100.0]), np.array([1.0]), 301.0, "[M+H+Na]2+", "positive")
    assert LibrarySearchGenerator(index).generate(MoleculeQuery("q", (odd,))) == []


def test_mask_hides_query_library_but_keeps_other_libraries(index: LibraryIndex) -> None:
    fold = fold_of("AAAA")
    class1 = index.mask_excluding(["enveda-np-examples"], [fold])
    disjoint = index.mask_excluding_structures([fold])
    assert class1.sum() == index.n_spectra - 1
    assert "AAAA" in index.structures_with_spectra(class1)
    assert "AAAA" not in index.structures_with_spectra(disjoint)
    query = MoleculeQuery("q", (_spectrum("q1", ISOMER_MASS, [100.0, 150.0, 201.0]),))
    hidden = LibrarySearchGenerator(index, allowed=disjoint).generate(query)
    assert "AAAA" not in {c.key for c in hidden}


def test_aggregations_rank_by_their_rule(index: LibraryIndex) -> None:
    # Spectrum 1 matches AAAA exactly; spectrum 2 matches BBBB's three references partially.
    query = MoleculeQuery(
        "q",
        (
            _spectrum("q1", ISOMER_MASS, [100.0, 150.0, 200.0]),
            _spectrum("q2", ISOMER_MASS, [110.0, 112.0, 160.0, 161.0, 162.0]),
        ),
    )
    best = LibrarySearchGenerator(index, LibrarySearchConfig(aggregation="max")).generate(query)
    summed = LibrarySearchGenerator(index, LibrarySearchConfig(aggregation="top3")).generate(query)
    assert best[0].key == "AAAA"
    assert summed[0].key == "BBBB"


def test_config_rejects_unknown_aggregation() -> None:
    with pytest.raises(ValueError):
        LibrarySearchConfig(aggregation="median")


def test_entropy_similarity_ranks_identical_spectrum_first(index: LibraryIndex) -> None:
    query = MoleculeQuery("q", (_spectrum("q1", ISOMER_MASS, [110.0, 160.0, 210.0]),))
    ranked = LibrarySearchGenerator(index, LibrarySearchConfig(similarity="entropy")).generate(query)
    assert ranked[0].key == "BBBB"
    assert ranked[0].features["library_cosine"] == pytest.approx(1.0, abs=1e-6)


def test_unknown_similarity_rejected() -> None:
    with pytest.raises(ValueError):
        LibrarySearchConfig(similarity="dot")


def test_mass_offset_recentres_the_window(index: LibraryIndex) -> None:
    shifted = ISOMER_MASS * (1 + 15e-6)  # precursor reads 15 ppm high: outside a 10 ppm window
    query = MoleculeQuery("q", (_spectrum("q1", shifted, [110.0, 160.0, 210.0]),))
    assert LibrarySearchGenerator(index).generate(query) == []
    found = LibrarySearchGenerator(index, LibrarySearchConfig(mass_offset_ppm=15.0)).generate(query)
    assert found[0].key == "BBBB"
