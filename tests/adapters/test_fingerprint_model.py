"""Fingerprint MLP: gradients, training on a tiny library, scoring, save/load."""

from __future__ import annotations

import numpy as np
import pytest

from casmi.adapters import fingerprint_model as fm
from casmi.adapters.library_index import LibraryIndex
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery, ReferenceSpectrum, Spectrum, Structure

H = TEST_ADDUCTS["[M+H]+"]
A = ("Oc1ccccc1CCO", "AAAA", 138.0681, [77.04, 95.05, 121.06])
B = ("CCCCCCCCO", "BBBB", 130.1358, [43.05, 57.07, 71.09])


def _ref(sid: str, smiles: str, key: str, mass: float, peaks: list[float]) -> ReferenceSpectrum:
    s = Spectrum(sid, np.array(peaks), np.array([1.0, 0.6, 0.3]), H.ion_mz(mass), "[M+H]+", "positive")
    return ReferenceSpectrum(s, Structure(smiles, key, None, mass), "gnps")


@pytest.fixture(scope="module")
def data() -> fm.TrainingData:
    return fm.training_data(LibraryIndex.build([_ref("a", *A), _ref("b", *B)]))


def test_training_data_layout(data: fm.TrainingData) -> None:
    assert data.x.shape[0] == 2 and data.fingerprints.shape == (2, fm.N_BITS // 8)
    assert not data.synthetic_only.any()


def test_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(0)
    model = fm.FingerprintMLP.init(6, (5,), seed=1)
    model.w = [w.astype(np.float64) for w in model.w]
    model.b = [b.astype(np.float64) for b in model.b]
    x = rng.random((3, 6))
    y = (rng.random((3, fm.N_BITS)) < 0.05).astype(np.float64)
    grads, _ = fm._gradients(model, x, y, 0.0, rng)

    def loss() -> float:
        return fm._bce(model.logits(x), y) * fm.N_BITS  # gradients are of the bit-summed loss

    for param, grad in ((model.w[0], grads[0]), (model.w[1], grads[1]), (model.b[0], grads[2])):
        pos = tuple(int(i) for i in np.unravel_index(np.argmax(np.abs(grad)), grad.shape))
        old = param[pos]
        param[pos] = old + 1e-6
        up = loss()
        param[pos] = old - 1e-6
        down = loss()
        param[pos] = old
        assert (up - down) / 2e-6 == pytest.approx(grad[pos], rel=1e-3, abs=1e-7)


def test_training_learns_and_scores_the_right_candidate(data: fm.TrainingData, tmp_path) -> None:
    config = fm.TrainConfig(epochs=150, batch=2, lr=3e-3, dropout=0.0, hidden=(64,))
    model = fm.train(data, exclude_fold=None, config=config, log=lambda _: None)
    model.save(tmp_path / "m.npz")
    model = fm.FingerprintMLP.load(tmp_path / "m.npz")
    query = MoleculeQuery("q", (_ref("q", *A).spectrum,))
    cands = [Candidate(B[0], "BBBB", 0.0, "pool"), Candidate(A[0], "AAAA", 0.0, "pool")]
    out = {c.key: c for c in fm.FingerprintScorer(model).rank(query, cands)}
    assert out["AAAA"].features["fp_ll"] > out["BBBB"].features["fp_ll"]
    assert out["AAAA"].score > out["BBBB"].score
    feature_only = {c.key: c for c in fm.FingerprintScorer(model, weight=0.0).rank(query, cands)}
    assert feature_only["AAAA"].score == feature_only["BBBB"].score == 0.0  # weight 0: feature, no rescoring
    assert feature_only["AAAA"].features["fp_ll"] == out["AAAA"].features["fp_ll"]
    selector = fm.FingerprintSelector(model)  # the same fp_ll, for structures not yet candidates
    scores = selector.scores(query, [B[0], A[0], "not a smiles"])
    assert scores[1] == pytest.approx(out["AAAA"].features["fp_ll"])
    assert scores[0] == pytest.approx(out["BBBB"].features["fp_ll"])
    assert scores[2] == float("-inf")


def test_excluded_fold_is_not_trained_on(data: fm.TrainingData) -> None:
    from casmi.domain.folds import fold_of

    fold = fold_of("AAAA")
    seen = []
    fm.train(data, exclude_fold=fold, config=fm.TrainConfig(epochs=1, hidden=(8,)), log=seen.append)
    expected = sum(fold_of(k) != fold for k in data.keys)
    assert f" {expected} spectra" in seen[0]


def test_on_epoch_sees_every_epoch(data: fm.TrainingData) -> None:
    seen: list[int] = []
    fm.train(
        data,
        None,
        fm.TrainConfig(epochs=3, batch=2, hidden=(8,)),
        log=lambda _: None,
        on_epoch=lambda n, _: seen.append(n),
    )
    assert seen == [1, 2, 3]


def test_excluded_fold_logs_a_held_out_loss(data: fm.TrainingData) -> None:
    lines: list[str] = []
    excluded = fm.fold_of(data.keys[0])
    fm.train(data, excluded, fm.TrainConfig(epochs=2, batch=2, hidden=(8,)), log=lines.append)
    assert all("held-out loss" in line for line in lines)
    lines.clear()
    fm.train(data, None, fm.TrainConfig(epochs=1, batch=2, hidden=(8,)), log=lines.append)
    assert "held-out" not in lines[0]
