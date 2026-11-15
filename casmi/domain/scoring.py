"""The competition metric on identity keys, and the paired bootstrap used to adopt changes.

Turning SMILES into keys needs RDKit and lives behind the ``StructureKeyer`` port; this module
only sees keys, so the rule itself stays pure and fast to test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from casmi.domain.candidates import MAX_RANK


def reciprocal_rank(guess_keys: Sequence[str | None], accepted: set[str], max_rank: int = MAX_RANK) -> float:
    """``1 / rank`` of the first guess whose key is accepted, or 0.0 (official rule)."""
    for rank, key in enumerate(guess_keys[:max_rank], 1):
        if key is not None and key in accepted:
            return 1.0 / rank
    return 0.0


def per_molecule_rr(
    accepted: Mapping[str, set[str]],
    guess_keys: Mapping[str, Sequence[str | None]],
    max_rank: int = MAX_RANK,
) -> dict[str, float]:
    """Reciprocal rank for every molecule in ``accepted``; missing predictions score 0."""
    return {m: reciprocal_rank(guess_keys.get(m, ()), keys, max_rank) for m, keys in accepted.items()}


def mean_rr(rr: Mapping[str, float]) -> float:
    """MRR over the molecules in ``rr``."""
    return float(np.mean(list(rr.values()))) if rr else 0.0


@dataclass(frozen=True, slots=True)
class PairedGain:
    """Paired comparison of a candidate pipeline against the current one on the same molecules.

    Attributes:
        mean_gain: MRR(candidate) - MRR(current).
        ci_low: Lower bound of the 95% bootstrap interval.
        ci_high: Upper bound of the 95% bootstrap interval.
        n: Number of molecules compared.
    """

    mean_gain: float
    ci_low: float
    ci_high: float
    n: int

    @property
    def significant(self) -> bool:
        """True when the whole interval is above zero."""
        return self.ci_low > 0


def paired_bootstrap(
    current: Mapping[str, float],
    candidate: Mapping[str, float],
    n_resamples: int = 2000,
    seed: int = 0,
) -> PairedGain:
    """Bootstrap the MRR gain of ``candidate`` over ``current`` by resampling molecules.

    Both mappings must cover the same molecules.
    """
    if current.keys() != candidate.keys():
        raise ValueError("paired comparison needs the same molecules on both sides")
    ids = sorted(current)
    diff = np.array([candidate[m] - current[m] for m in ids])
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(n_resamples, diff.size))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return PairedGain(float(diff.mean()), float(low), float(high), int(diff.size))
