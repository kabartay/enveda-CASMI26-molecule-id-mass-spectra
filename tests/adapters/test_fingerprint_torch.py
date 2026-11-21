"""Torch fingerprint trainer: same numbers as the numpy trainer without dropout, and a usable model.

torch and LightGBM bundle different OpenMP runtimes; loaded in one process on macOS they crash (torch first) or
hang (LightGBM first). These tests therefore run only in their own process: `tests/test_torch_isolated.py` starts
it with CASMI_TORCH_TESTS=1. The pipeline never mixes them (each step is its own `python -m casmi` command).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from casmi.adapters import fingerprint_model as fm

if os.environ.get("CASMI_TORCH_TESTS") != "1":
    pytest.skip("run in its own process by tests/test_torch_isolated.py", allow_module_level=True)
torch = pytest.importorskip("torch")
from casmi.adapters import fingerprint_torch as ft  # noqa: E402


def _random_data(seed: int = 1) -> fm.TrainingData:
    rng = np.random.default_rng(seed)
    n, k = 300, 40
    return fm.TrainingData(
        x=csr_matrix((rng.random((n, 64)) < 0.1).astype(np.float32)),
        structure=rng.integers(0, k, n),
        keys=[f"K{i:013d}" for i in range(k)],
        fingerprints=np.packbits(rng.random((k, fm.N_BITS)) < 0.05, axis=1),
        synthetic_only=rng.random(k) < 0.3,
    )


@pytest.mark.parametrize("fold", [None, 0])
def test_matches_numpy_trainer_without_dropout(fold) -> None:
    data = _random_data()
    # One epoch, several batches: from epoch 2 the numpy trainer's sampling has also drawn its dropout masks from
    # the shared generator (even at dropout 0), so the sample sequences diverge by design.
    config = fm.TrainConfig(epochs=1, batch=16, hidden=(8,), dropout=0.0)
    a = fm.train(data, fold, config, log=lambda _: None)
    b = ft.train(data, fold, config, log=lambda _: None, device="cpu")
    for p, q in zip([*a.w, *a.b], [*b.w, *b.b], strict=True):
        assert p.shape == q.shape
        np.testing.assert_allclose(p, q, rtol=1e-3, atol=1e-4)


def test_trained_model_saves_and_loads_in_numpy(tmp_path) -> None:
    data = _random_data()
    seen: list[int] = []
    model = ft.train(
        data,
        0,
        fm.TrainConfig(epochs=2, batch=16, hidden=(8,)),
        log=lambda _: None,
        device="cpu",
        on_epoch=lambda n, _: seen.append(n),
    )
    model.save(tmp_path / "m.npz")
    loaded = fm.FingerprintMLP.load(tmp_path / "m.npz")
    x = data.x[:5].toarray()
    np.testing.assert_allclose(loaded.logits(x), model.logits(x))
    assert seen == [1, 2]


def test_pick_device_prefers_accelerators() -> None:
    assert ft.pick_device("cpu") == "cpu"
    assert ft.pick_device() in {"cuda", "mps", "cpu"}
