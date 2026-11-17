"""Spectrum binning for the fingerprint model."""

from __future__ import annotations

import numpy as np

from casmi.domain.binning import ADDUCT_LIST, BinningConfig, dense, spectrum_features

CFG = BinningConfig()


def test_layout_and_values() -> None:
    idx, val = spectrum_features(
        np.array([100.2, 100.7, 150.0]), np.array([0.25, 1.0, 0.04]), 200.0, "positive", "[M+H]+"
    )
    v = dense(idx, val)
    assert v.size == CFG.size
    assert v[100] == 1.0  # 100.2 and 100.7 share bin 100; the max (sqrt 1.0) wins
    assert v[150] == np.float32(0.2)  # sqrt(0.04)
    assert v[CFG.n_mz + 50] == np.float32(0.2)  # neutral loss 200 - 150 = 50
    base = CFG.n_mz + CFG.n_loss
    assert v[base] == 1.0 and v[base + 1] == 0.0  # positive mode
    assert v[base + 2 + ADDUCT_LIST.index("[M+H]+")] == 1.0
    assert v[-1] == np.float32(0.2)  # precursor / 1000
    assert np.all(np.diff(idx) > 0)


def test_peaks_above_precursor_and_below_floor_dropped() -> None:
    idx, _ = spectrum_features(np.array([50.0, 250.0, 120.0]), np.array([1.0, 1.0, 0.001]), 200.0, "negative", "[M-H]-")
    v = dense(idx, _)
    assert v[50] > 0 and v[250] == 0 and v[120] == 0


def test_unknown_adduct_gets_its_own_slot_and_empty_spectrum_is_valid() -> None:
    idx, val = spectrum_features(np.array([]), np.array([]), 300.0, "positive", "[M+X]+")
    v = dense(idx, val)
    assert v[CFG.n_mz + CFG.n_loss + 2 + len(ADDUCT_LIST)] == 1.0
    assert v[: CFG.n_mz + CFG.n_loss].sum() == 0
