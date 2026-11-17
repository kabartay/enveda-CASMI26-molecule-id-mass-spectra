"""Leader-safe ranking: a confident library match keeps rank 1.

Public notebooks found that rank 1 is where re-ranking gains and loses most: letting a learned score
move the leader away from a strong library match lost 0.02-0.11 on their board. This ranker runs last:
if the candidate with the highest ``library_cosine`` reaches ``tau``, it is lifted above every other
candidate; the order of the rest is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery


@dataclass(frozen=True, slots=True)
class LeaderSafeRanker:
    """``CandidateRanker`` that pins a confident library match at rank 1.

    Attributes:
        tau: Minimum ``library_cosine`` for the pin.
    """

    tau: float = 0.8

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates; the confident leader (every copy of its key) scored above the rest."""
        if not candidates:
            return candidates
        leader = max(candidates, key=lambda c: c.features.get("library_cosine", 0.0))
        if leader.features.get("library_cosine", 0.0) < self.tau:
            return candidates
        top = max(c.score for c in candidates) + 1.0
        return [replace(c, score=top) if c.key == leader.key else c for c in candidates]
