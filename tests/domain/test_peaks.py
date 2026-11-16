import numpy as np
import pytest

from casmi.domain.peaks import CleaningConfig, clean_peaks, cosine


def test_clean_drops_floor_and_above_precursor_and_normalises():
    mz, inten = clean_peaks(np.array([50.0, 100.0, 150.0, 305.0]), np.array([0.001, 1.0, 0.5, 0.9]), 300.0)
    assert mz.tolist() == [100.0, 150.0]
    assert np.linalg.norm(inten) == pytest.approx(1.0)


def test_clean_top_n_keeps_most_intense():
    mz, _ = clean_peaks(np.arange(10.0, 20.0), np.linspace(0.1, 1.0, 10), 100.0, CleaningConfig(top_n=3))
    assert mz.tolist() == [17.0, 18.0, 19.0]


def test_clean_empty_when_too_few_peaks():
    mz, inten = clean_peaks(np.array([10.0]), np.array([1.0]), 100.0, CleaningConfig(min_peaks=2))
    assert mz.size == inten.size == 0


def test_cosine_identical_is_one_and_disjoint_is_zero():
    mz, inten = clean_peaks(np.array([50.0, 80.0, 120.0]), np.array([0.2, 1.0, 0.6]), 200.0)
    assert cosine(mz, inten, mz, inten)[0] == pytest.approx(1.0)
    assert cosine(mz, inten, mz + 5.0, inten) == (0.0, 0)


def test_cosine_matches_each_peak_once():
    a = (np.array([100.0]), np.array([1.0]))
    b = (np.array([99.995, 100.005]), np.array([2**-0.5, 2**-0.5]))
    score, matched = cosine(*a, *b, tolerance_da=0.01)
    assert matched == 1
    assert score == pytest.approx(2**-0.5)


def test_modified_cosine_uses_shift():
    a = (np.array([100.0, 150.0]), np.array([2**-0.5, 2**-0.5]))
    b = (np.array([100.0, 136.0]), np.array([2**-0.5, 2**-0.5]))
    assert cosine(*a, *b)[0] == pytest.approx(0.5)
    assert cosine(*a, *b, shift=14.0)[0] == pytest.approx(1.0)


def test_cosine_many_matches_pairwise_cosine() -> None:
    from casmi.domain.peaks import clean_peaks, cosine, cosine_many

    rng = np.random.default_rng(0)
    query = clean_peaks(np.sort(rng.uniform(50, 500, 40)), rng.uniform(0.01, 1, 40), 600.0)
    refs = []
    for _ in range(20):
        shared = rng.choice(query[0], 15, replace=False) + rng.normal(0, 0.003, 15)
        mz = np.concatenate([shared, rng.uniform(50, 500, 25)])
        refs.append(clean_peaks(mz, rng.uniform(0.01, 1, mz.size), 600.0))
    owner = np.concatenate([np.full(r[0].size, i) for i, r in enumerate(refs)])
    scores, counts = cosine_many(
        *query, np.concatenate([r[0] for r in refs]), np.concatenate([r[1] for r in refs]), owner, 20
    )
    expected = [cosine(*query, *r) for r in refs]
    np.testing.assert_allclose(scores, [e[0] for e in expected], atol=0.02)
    assert np.abs(counts - [e[1] for e in expected]).max() <= 1


def test_cosine_many_identical_and_empty() -> None:
    from casmi.domain.peaks import clean_peaks, cosine_many

    mz, inten = clean_peaks(np.array([100.0, 200.0, 300.0]), np.array([1.0, 0.5, 0.2]), 400.0)
    scores, counts = cosine_many(mz, inten, mz, inten, np.zeros(3, dtype=int), 2)
    assert scores[0] == pytest.approx(1.0) and counts[0] == 3
    assert scores[1] == 0 and counts[1] == 0
    empty, _ = cosine_many(np.empty(0), np.empty(0), mz, inten, np.zeros(3, dtype=int), 1)
    assert empty[0] == 0
