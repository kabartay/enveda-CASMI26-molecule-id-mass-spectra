"""Fixed-length spectrum features for the fingerprint model (A5), shared by training and inference.

A spectrum becomes a sparse vector: the strongest peaks (sqrt intensity, base peak = 1) binned by
fragment m/z and by neutral loss (precursor minus fragment), plus one-hot ionisation mode and adduct
and the scaled precursor mass. Training (on Kaggle, torch) and inference (numpy) both call
``spectrum_features``, so the two can never disagree on the layout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.domain.adducts import TEST_ADDUCTS

ADDUCT_LIST = tuple(sorted(TEST_ADDUCTS))


@dataclass(frozen=True, slots=True)
class BinningConfig:
    """Feature layout.

    Attributes:
        max_mz: Fragment bins cover [0, max_mz) Da in ``bin_da`` steps.
        max_loss: Neutral-loss bins cover [0, max_loss) Da.
        bin_da: Bin width (Da).
        top_n: Peaks kept (most intense).
        relative_floor: Peaks below this fraction of the base peak are dropped.
    """

    max_mz: float = 1000.0
    max_loss: float = 300.0
    bin_da: float = 1.0
    top_n: int = 100
    relative_floor: float = 0.005

    @property
    def n_mz(self) -> int:
        return int(self.max_mz / self.bin_da)

    @property
    def n_loss(self) -> int:
        return int(self.max_loss / self.bin_da)

    @property
    def size(self) -> int:
        """Length of the feature vector."""
        return self.n_mz + self.n_loss + 2 + len(ADDUCT_LIST) + 1 + 1


def spectrum_features(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mz: float,
    ionization_mode: str,
    adduct: str,
    config: BinningConfig = BinningConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse features of one spectrum: (indices, values), indices unique and ascending."""
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    idx: list[np.ndarray] = []
    val: list[np.ndarray] = []
    if mz.size and intensity.max() > 0:
        keep = (intensity >= config.relative_floor * intensity.max()) & (mz < precursor_mz + 0.5)
        mz, intensity = mz[keep], intensity[keep]
        if mz.size > config.top_n:
            top = np.argpartition(intensity, -config.top_n)[-config.top_n :]
            mz, intensity = mz[top], intensity[top]
        if mz.size:
            weight = np.sqrt(intensity / intensity.max())
            frag = (mz / config.bin_da).astype(np.int64)
            ok = (frag >= 0) & (frag < config.n_mz)
            idx.append(frag[ok])
            val.append(weight[ok])
            loss = ((precursor_mz - mz) / config.bin_da).astype(np.int64)
            ok = (loss >= 1) & (loss < config.n_loss)
            idx.append(config.n_mz + loss[ok])
            val.append(weight[ok])
    base = config.n_mz + config.n_loss
    meta_idx = [base + (0 if ionization_mode == "positive" else 1)]
    adduct_pos = ADDUCT_LIST.index(adduct) if adduct in ADDUCT_LIST else len(ADDUCT_LIST)
    meta_idx.append(base + 2 + adduct_pos)
    idx.append(np.array(meta_idx, dtype=np.int64))
    val.append(np.ones(2))
    idx.append(np.array([config.size - 1], dtype=np.int64))
    val.append(np.array([precursor_mz / 1000.0]))
    indices = np.concatenate(idx)
    values = np.concatenate(val)
    order = np.argsort(indices, kind="stable")
    indices, values = indices[order], values[order]
    unique, start = np.unique(indices, return_index=True)
    return unique, np.maximum.reduceat(values, start)  # max per bin


def dense(indices: np.ndarray, values: np.ndarray, config: BinningConfig = BinningConfig()) -> np.ndarray:
    """The feature vector as a dense float32 array."""
    out = np.zeros(config.size, dtype=np.float32)
    out[indices] = values
    return out
