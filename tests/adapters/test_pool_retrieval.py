"""Pool retrieval and tiered merging on a hand-built pool."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.adapters.library_index import LibraryIndex
from casmi.adapters.library_search import LibrarySearchGenerator
from casmi.adapters.pool_retrieval import CandidatePool, PoolRetrievalConfig, PoolRetrievalGenerator, TieredRanker
from casmi.application.identify import IdentifyMolecules
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.spectrum import MoleculeQuery, ReferenceSpectrum, Spectrum, Structure

MASS = 300.1
H = TEST_ADDUCTS["[M+H]+"]


def _spectrum(sid: str, mass: float, peaks: list[float]) -> Spectrum:
    return Spectrum(sid, np.array(peaks), np.linspace(1.0, 0.5, len(peaks)), H.ion_mz(mass), "[M+H]+", "positive")


def _ref(sid: str, key: str, peaks: list[float], mass: float = MASS) -> ReferenceSpectrum:
    return ReferenceSpectrum(_spectrum(sid, mass, peaks), Structure(f"smiles-{key}", key, None, mass), "gnps")


# Training: TRAIN (only in training) and BOTH (training and COCONUT). COCONUT: BOTH, NPONLY, FAR (other mass).
REFERENCES = [_ref("t1", "TRAIN", [100.0, 150.0, 200.0]), _ref("b1", "BOTH", [110.0, 160.0, 210.0])]
COCONUT = pl.DataFrame(
    {
        "key": ["BOTH", "NPONLY", "FAR"],
        "smiles": ["coco-BOTH", "coco-NPONLY", "coco-FAR"],
        "monoisotopic_mass": [MASS, MASS * (1 + 3e-6), 450.2],
        "np_likeness": [1.0, 2.0, 0.0],
        "annotation_level": [3, 5, 1],
        "n_entries": [2, 1, 1],
    }
)


@pytest.fixture(scope="module")
def index() -> LibraryIndex:
    return LibraryIndex.build(REFERENCES)


@pytest.fixture(scope="module")
def pool(index: LibraryIndex) -> CandidatePool:
    return CandidatePool.build(COCONUT, index)


def _query(peaks: list[float]) -> MoleculeQuery:
    return MoleculeQuery("q", (_spectrum("q1", MASS, peaks),))


def test_pool_has_one_row_per_key_sorted_by_mass(pool: CandidatePool) -> None:
    assert sorted(pool.keys) == ["BOTH", "FAR", "NPONLY", "TRAIN"]
    assert np.all(np.diff(pool.mass) >= 0)
    both = pool.keys.index("BOTH")
    assert pool.smiles[both] == "smiles-BOTH"  # training SMILES win
    assert pool.in_coconut[both] and pool.n_train_spectra[both] == 1
    assert pool.np_likeness[both] == 1.0


def test_window_proposes_isomers_only(pool: CandidatePool) -> None:
    keys = {c.key for c in PoolRetrievalGenerator(pool).generate(_query([100.0]))}
    assert keys == {"TRAIN", "BOTH", "NPONLY"}


def test_coconut_only_structure_is_proposed(pool: CandidatePool) -> None:
    cands = {c.key: c for c in PoolRetrievalGenerator(pool).generate(_query([100.0]))}
    assert cands["NPONLY"].features["pool_in_coconut"] == 1.0
    assert cands["NPONLY"].features["pool_mass_error_ppm"] == pytest.approx(3.0, abs=0.1)


def test_hidden_training_only_structure_disappears(pool: CandidatePool) -> None:
    keys = {c.key for c in PoolRetrievalGenerator(pool, hidden_keys={"TRAIN"}).generate(_query([100.0]))}
    assert "TRAIN" not in keys


def test_hidden_structure_in_coconut_stays_without_measured_prior(pool: CandidatePool) -> None:
    open_ = {c.key: c for c in PoolRetrievalGenerator(pool).generate(_query([100.0]))}
    hidden = {c.key: c for c in PoolRetrievalGenerator(pool, hidden_keys={"BOTH"}).generate(_query([100.0]))}
    assert hidden["BOTH"].features["pool_n_train_spectra"] == 0.0
    assert hidden["BOTH"].score == pytest.approx(open_["BOTH"].score - PoolRetrievalConfig().weights.measured)


def test_excluded_key_is_never_proposed_even_from_coconut(pool: CandidatePool) -> None:
    gen = PoolRetrievalGenerator(pool, hidden_keys={"BOTH"}, excluded_keys={"BOTH", "NPONLY"})
    assert {c.key for c in gen.generate(_query([100.0]))} == {"TRAIN"}
    assert not any(ok for k, ok in zip(pool.keys, gen.proposable, strict=True) if k in {"BOTH", "NPONLY"})


def test_unknown_adduct_gives_nothing(pool: CandidatePool) -> None:
    s = Spectrum("x", np.array([100.0]), np.array([1.0]), H.ion_mz(MASS), "[M+X]+", "positive")
    assert PoolRetrievalGenerator(pool).generate(MoleculeQuery("q", (s,))) == []


def test_tiers_library_match_then_pool_then_fallback(index: LibraryIndex, pool: CandidatePool) -> None:
    identify = IdentifyMolecules(
        [LibrarySearchGenerator(index), PoolRetrievalGenerator(pool, hidden_keys={"BOTH"})], ranker=TieredRanker()
    )
    ranked = identify.candidates_for(_query([100.0, 150.0, 200.0]))  # matches TRAIN's spectrum
    assert ranked[0].key == "TRAIN" and ranked[0].source == "library"
    assert [c.key for c in ranked].count("BOTH") == 1  # one slot per key
    assert {c.source for c in ranked[1:]} == {"pool"}  # pool prior beats the library fallback of BOTH


PUBCHEMLITE = pl.DataFrame(
    {
        "key": ["NPONLY", "PCLONLY"],
        "smiles": ["pcl-NPONLY", "pcl-PCLONLY"],
        "monoisotopic_mass": [MASS * (1 + 3e-6), MASS * (1 - 2e-6)],
        "pubmed_count": [100, 0],
        "patent_count": [0, 0],
        "annotation_types": [3, 1],
    }
)


def test_pubchemlite_adds_candidates_and_popularity(index: LibraryIndex) -> None:
    from casmi.adapters.pool_retrieval import PriorWeights

    pool = CandidatePool.build(COCONUT, index, PUBCHEMLITE)
    assert sorted(pool.keys) == ["BOTH", "FAR", "NPONLY", "PCLONLY", "TRAIN"]
    i = pool.keys.index("NPONLY")
    assert pool.in_coconut[i] and pool.in_pubchemlite[i]
    assert pool.popularity[i] == pytest.approx(np.log1p(100))
    assert pool.smiles[i] == "coco-NPONLY" or pool.smiles[i] == "pcl-NPONLY"
    plain = {c.key: c for c in PoolRetrievalGenerator(pool).generate(_query([100.0]))}
    assert "PCLONLY" in plain and plain["NPONLY"].features["pool_popularity"] > 0
    weighted = PoolRetrievalGenerator(pool, PoolRetrievalConfig(weights=PriorWeights(popularity=1.0)))
    lifted = {c.key: c for c in weighted.generate(_query([100.0]))}
    assert lifted["NPONLY"].score - plain["NPONLY"].score == pytest.approx(np.log1p(100))


def test_hidden_structure_in_pubchemlite_only_stays(index: LibraryIndex) -> None:
    extra = pl.DataFrame({**{k: PUBCHEMLITE[k].to_list()[:1] for k in PUBCHEMLITE.columns}, "key": ["TRAIN"]})
    pool = CandidatePool.build(COCONUT, index, extra)
    keys = {c.key for c in PoolRetrievalGenerator(pool, hidden_keys={"TRAIN"}).generate(_query([100.0]))}
    assert "TRAIN" in keys


def test_pubchemlite_parquet_round_trip(tmp_path) -> None:
    from casmi.adapters import pubchemlite

    path = tmp_path / "pcl.parquet"
    PUBCHEMLITE.write_parquet(path)
    assert pubchemlite.load(path).equals(PUBCHEMLITE)
