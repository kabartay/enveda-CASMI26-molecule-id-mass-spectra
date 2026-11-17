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


def cosine_many(
    mz_q: np.ndarray,
    int_q: np.ndarray,
    mz_refs: np.ndarray,
    int_refs: np.ndarray,
    owner: np.ndarray,
    n_refs: int,
    tolerance_da: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine of one cleaned query against many cleaned references at once.

    The references' peaks are concatenated in ``mz_refs``/``int_refs``; ``owner[i]`` is the reference
    index (0..n_refs-1) of peak ``i``. Each reference peak is matched to its nearest query peak within
    ``tolerance_da``; each query peak then keeps only its best partner per reference, so the matching
    is one-to-one. It equals the greedy ``cosine`` whenever no two peaks of a spectrum lie within
    ``tolerance_da`` of the same partner, and is a close approximation otherwise.

    Returns:
        Scores in [0, 1] and matched-peak counts, both of length ``n_refs``.
    """
    scores = np.zeros(n_refs)
    counts = np.zeros(n_refs, dtype=np.int64)
    n_q = mz_q.size
    if n_q == 0 or mz_refs.size == 0:
        return scores, counts
    mz_refs = np.asarray(mz_refs, dtype=np.float64)
    idx = np.searchsorted(mz_q, mz_refs)
    left = np.clip(idx - 1, 0, n_q - 1)
    right = np.clip(idx, 0, n_q - 1)
    d_left = np.abs(mz_refs - mz_q[left])
    d_right = np.abs(mz_q[right] - mz_refs)
    nearest = np.where(d_right < d_left, right, left)
    hit = np.minimum(d_left, d_right) <= tolerance_da
    if not hit.any():
        return scores, counts
    nearest = nearest[hit]
    cell = owner[hit].astype(np.int64) * n_q + nearest
    product = np.asarray(int_refs, dtype=np.float64)[hit] * int_q[nearest]
    order = np.lexsort((-product, cell))
    cell, product = cell[order], product[order]
    first = np.ones(cell.size, dtype=bool)
    first[1:] = cell[1:] != cell[:-1]
    ref = cell[first] // n_q
    scores = np.minimum(np.bincount(ref, weights=product[first], minlength=n_refs), 1.0)
    counts = np.bincount(ref, minlength=n_refs)
    return scores, counts


def _xlogx(x: np.ndarray) -> np.ndarray:
    """x * ln(x), with 0 for x <= 0."""
    out = np.zeros_like(x, dtype=np.float64)
    pos = x > 0
    out[pos] = x[pos] * np.log(x[pos])
    return out


def entropy_probabilities(
    sqrt_l2: np.ndarray, owner: np.ndarray | None = None, n: int = 1, weighting: bool = True
) -> np.ndarray:
    """Peak probabilities for entropy similarity from ``clean_peaks`` output (sqrt intensities, L2 = 1).

    Linear intensities are the squares; each spectrum is normalised to sum 1. With ``weighting``,
    spectra of spectral entropy S < 3 get intensities raised to 0.25 + 0.25 S and renormalised
    (Li et al., Nat. Methods 18, 1524 (2021)), which flattens spectra dominated by a few peaks.

    Args:
        sqrt_l2: Concatenated intensities of ``n`` spectra.
        owner: Spectrum index (0..n-1) of each peak; ``None`` for a single spectrum.
        n: Number of spectra.
    """
    owner = np.zeros(sqrt_l2.size, dtype=np.int64) if owner is None else owner.astype(np.int64)
    linear = np.asarray(sqrt_l2, dtype=np.float64) ** 2
    total = np.bincount(owner, weights=linear, minlength=n)
    p = linear / np.where(total > 0, total, 1.0)[owner]
    if not weighting or p.size == 0:
        return p
    entropy = -np.bincount(owner, weights=_xlogx(p), minlength=n)
    exponent = np.where(entropy < 3.0, 0.25 + 0.25 * entropy, 1.0)
    p = p ** exponent[owner]
    total = np.bincount(owner, weights=p, minlength=n)
    return p / np.where(total > 0, total, 1.0)[owner]


def entropy_many(
    mz_q: np.ndarray,
    p_q: np.ndarray,
    mz_refs: np.ndarray,
    p_refs: np.ndarray,
    owner: np.ndarray,
    n_refs: int,
    tolerance_da: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Spectral entropy similarity of one query against many references (Li et al. 2021).

    With both spectra normalised to sum 1, 1 - (2 S(AB) - S(A) - S(B)) / ln 4 reduces to a sum over
    matched peak pairs of ((p + r) ln(p + r) - p ln p - r ln r) / ln 4, so unmatched peaks need no
    work. Matching is the one-to-one nearest-peak matching of ``cosine_many`` (best pair per query
    peak and reference).

    Returns:
        Similarities in [0, 1] and matched-peak counts, both of length ``n_refs``.
    """
    scores = np.zeros(n_refs)
    counts = np.zeros(n_refs, dtype=np.int64)
    n_q = mz_q.size
    if n_q == 0 or mz_refs.size == 0:
        return scores, counts
    mz_refs = np.asarray(mz_refs, dtype=np.float64)
    idx = np.searchsorted(mz_q, mz_refs)
    left = np.clip(idx - 1, 0, n_q - 1)
    right = np.clip(idx, 0, n_q - 1)
    d_left = np.abs(mz_refs - mz_q[left])
    d_right = np.abs(mz_q[right] - mz_refs)
    nearest = np.where(d_right < d_left, right, left)
    hit = np.minimum(d_left, d_right) <= tolerance_da
    if not hit.any():
        return scores, counts
    nearest = nearest[hit]
    cell = owner[hit].astype(np.int64) * n_q + nearest
    r = np.asarray(p_refs, dtype=np.float64)[hit]
    p = np.asarray(p_q, dtype=np.float64)[nearest]
    order = np.lexsort((-(p * r), cell))
    cell, p, r = cell[order], p[order], r[order]
    first = np.ones(cell.size, dtype=bool)
    first[1:] = cell[1:] != cell[:-1]
    cell, p, r = cell[first], p[first], r[first]
    gain = (_xlogx(p + r) - _xlogx(p) - _xlogx(r)) / np.log(4.0)
    ref = cell // n_q
    scores = np.clip(np.bincount(ref, weights=gain, minlength=n_refs), 0.0, 1.0)
    counts = np.bincount(ref, minlength=n_refs)
    return scores, counts
