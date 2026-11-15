"""Peak-list processing and spectral similarity, as pure functions on numpy arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CleaningConfig:
    """Peak curation settings (see the data-description page, "Common curation methods").

    Attributes:
        relative_floor: Drop peaks below this fraction of the base peak.
        above_precursor_da: Drop peaks heavier than precursor m/z plus this margin.
        top_n: Keep at most this many most intense peaks (0 keeps all).
        min_peaks: Spectra with fewer peaks after cleaning are reported as empty.
        intensity_power: Intensity transform exponent (0.5 = square root).
    """

    relative_floor: float = 0.01
    above_precursor_da: float = 2.0
    top_n: int = 128
    min_peaks: int = 1
    intensity_power: float = 0.5


def clean_peaks(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mz: float,
    config: CleaningConfig = CleaningConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the curation in ``config`` and return transformed peaks sorted by m/z.

    The returned intensities are L2-normalised after the power transform, so a cosine is a dot
    product. Returns two empty arrays when fewer than ``config.min_peaks`` peaks survive.
    """
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    if mz.size:
        base = intensity.max()
        keep = (intensity >= config.relative_floor * base) & (mz <= precursor_mz + config.above_precursor_da)
        mz, intensity = mz[keep], intensity[keep]
    if config.top_n and mz.size > config.top_n:
        idx = np.argpartition(intensity, -config.top_n)[-config.top_n :]
        mz, intensity = mz[idx], intensity[idx]
    if mz.size < max(config.min_peaks, 1):
        return np.empty(0), np.empty(0)
    order = np.argsort(mz, kind="stable")
    mz, intensity = mz[order], intensity[order] ** config.intensity_power
    return mz, intensity / np.linalg.norm(intensity)


def cosine(
    mz_a: np.ndarray,
    int_a: np.ndarray,
    mz_b: np.ndarray,
    int_b: np.ndarray,
    tolerance_da: float = 0.01,
    shift: float = 0.0,
) -> tuple[float, int]:
    """Greedy cosine similarity between two cleaned, L2-normalised peak lists.

    Peak pairs within ``tolerance_da`` are matched one-to-one, highest intensity product first,
    the usual library-search approximation of the optimal assignment. With ``shift`` != 0, a peak
    in ``b`` may also match ``a`` after moving by ``shift`` (the modified cosine, where ``shift``
    is the precursor m/z difference).

    Returns:
        The score in [0, 1] and the number of matched peaks.
    """
    if mz_a.size == 0 or mz_b.size == 0:
        return 0.0, 0
    pairs: list[tuple[float, int, int]] = []
    shifts = (0.0, shift) if shift else (0.0,)
    for s in shifts:
        target = mz_b + s
        lo = np.searchsorted(target, mz_a - tolerance_da, side="left")
        hi = np.searchsorted(target, mz_a + tolerance_da, side="right")
        for i in np.nonzero(hi > lo)[0]:
            for j in range(lo[i], hi[i]):
                pairs.append((int_a[i] * int_b[j], int(i), int(j)))
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    score = 0.0
    for product, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        score += product
    return float(min(score, 1.0)), len(used_a)
