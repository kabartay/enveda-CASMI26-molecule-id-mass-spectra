"""Finishing a ranked list: who holds rank 1, and how a prior reorders ranks 2-25.

Public pipelines found that rank 1 is where scores are lost: priors and neural scores that reach rank 1 cost 0.02 to
0.05 on their board, while the same signals applied to ranks 2-25 only gained (documentation prior +0.010). A
``Variant`` names one finishing policy, so a single prediction run can write several submissions that differ only
in how their lists are finished.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import numpy as np

from casmi.application.identify import RankerChain
from casmi.application.leader import LeaderSafeRanker
from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery


def by_order(candidates: Sequence[Candidate]) -> list[Candidate]:
    """The candidates, best first, with scores that restate their order (n-1 for the first, 0 for the last).

    Rankers that work on scores can then follow a reorder that changed the order but not the scores.
    """
    n = len(candidates)
    return [replace(c, score=float(n - 1 - i)) for i, c in enumerate(candidates)]


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


@dataclass(frozen=True, slots=True)
class TailPriorRanker:
    """``CandidateRanker`` that keeps rank 1 and reorders the next ``depth - 1`` by score plus a prior.

    Within the top ``depth`` candidates, every candidate but the leader is scored z(score) + ``weight`` x
    ``feature`` (absent: 0), as the public pipelines add 0.15 x documentation to a standardised score. Candidates
    below ``depth`` keep their order under the reordered ones.

    Attributes:
        weight: Prior weight per unit of ``feature``.
        feature: Candidate feature holding the prior (for example ``pool_popularity`` or ``tier_popularity``).
        depth: How many of the best candidates take part (the leader included).
    """

    weight: float
    feature: str = "pool_popularity"
    depth: int = 100

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates; the leader first, then the reordered tail, then the rest in their order."""
        ordered = sorted(candidates, key=lambda c: -c.score)
        head, rest = ordered[: self.depth], ordered[self.depth :]
        if len(head) < 3 or self.weight == 0:
            return ordered
        tail = head[1:]
        prior = np.array([c.features.get(self.feature, 0.0) for c in tail])
        new = _z(np.array([c.score for c in tail])) + self.weight * prior
        tail = [tail[i] for i in np.argsort(-new, kind="stable")]
        return by_order([head[0], *tail, *rest])


@dataclass(frozen=True, slots=True)
class DemoteKeys:
    """``CandidateRanker`` that moves candidates with the given keys below all others, rank 1 included.

    For structures known to lie outside the test's chemical space (E180X: training structures measured only in the
    synthetic enveda-180 library and in no natural-product table). Order within each group is kept.

    Attributes:
        keys: Keys to demote.
    """

    keys: frozenset[str]

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates, best first, demoted ones last."""
        ordered = sorted(candidates, key=lambda c: -c.score)
        kept = [c for c in ordered if c.key not in self.keys]
        return by_order([*kept, *(c for c in ordered if c.key in self.keys)])


@dataclass(frozen=True, slots=True)
class Variant:
    """One finishing policy, written as its own submission.

    Attributes:
        name: File tag (``submission_<name>.csv``).
        leader_tau: Pin the best library match at rank 1 when its cosine reaches this (``None``: off).
        tail_weight: Weight of the ranks 2-25 prior (0: off).
        tail_feature: Candidate feature the prior reads.
        network_lam: In-test network weight applied to the first 25 before the other steps (0: off).
        demote: Move the keys given to ``ranker`` (E180X) below all others.
    """

    name: str
    leader_tau: float | None = None
    tail_weight: float = 0.0
    tail_feature: str = "pool_popularity"
    network_lam: float = 0.0
    demote: bool = False

    def ranker(self, demoted: Collection[str] = ()) -> RankerChain:
        """Leader pin, demotion of ``demoted`` keys (when ``demote``), then the tail prior, over a best-first list."""
        rankers: list = []
        if self.leader_tau is not None:
            rankers.append(LeaderSafeRanker(self.leader_tau))
        if self.demote:
            rankers.append(DemoteKeys(frozenset(demoted)))
        if self.tail_weight:
            rankers.append(TailPriorRanker(self.tail_weight, self.tail_feature))
        return RankerChain(rankers)


def parse_variant(spec: str) -> Variant:
    """A ``Variant`` from ``name[:tau=X][:tail=W][:feat=F][:lam=L][:e180=1]``.

    Raises:
        ValueError: On an unknown key or a missing name.
    """
    name, *parts = spec.split(":")
    if not name:
        raise ValueError(f"variant without a name: {spec!r}")
    fields: dict = {}
    keys = {"tau": ("leader_tau", float), "tail": ("tail_weight", float), "lam": ("network_lam", float)}
    for part in parts:
        key, _, value = part.partition("=")
        if key == "feat":
            fields["tail_feature"] = value
        elif key == "e180":
            fields["demote"] = value not in ("0", "")
        elif key in keys:
            attr, cast = keys[key]
            fields[attr] = cast(value)
        else:
            raise ValueError(f"unknown variant key {key!r} in {spec!r} (tau, tail, feat, lam, e180)")
    return Variant(name, **fields)
