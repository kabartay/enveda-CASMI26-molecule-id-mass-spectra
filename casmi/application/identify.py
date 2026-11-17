"""Use case: produce a ranked list of up to 25 structures for every query molecule."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from casmi.application.ports import CandidateGenerator, CandidateRanker
from casmi.domain.candidates import MAX_RANK, Candidate, top_k
from casmi.domain.spectrum import MoleculeQuery

# A valid structure used only when nothing was proposed: the submission rules reject an empty list.
FALLBACK_SMILES = "C"


@dataclass
class RankerChain:
    """``CandidateRanker`` that applies several rankers in order."""

    rankers: Sequence[CandidateRanker]

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """Candidates after every ranker in turn."""
        for ranker in self.rankers:
            candidates = ranker.rank(query, candidates)
        return candidates


@dataclass
class IdentifyMolecules:
    """Generate candidates from every generator, optionally re-rank, then keep the best 25 distinct keys.

    Attributes:
        generators: Candidate sources; their outputs are pooled.
        ranker: Optional re-ranker applied to the pooled candidates.
        max_rank: Length of each submitted list.
        fallback_smiles: Emitted when no candidate survives, so the submission stays valid.
    """

    generators: Sequence[CandidateGenerator]
    ranker: CandidateRanker | None = None
    max_rank: int = MAX_RANK
    fallback_smiles: str = FALLBACK_SMILES

    def candidates_for(self, query: MoleculeQuery) -> list[Candidate]:
        """Pooled, re-ranked, deduplicated candidates for one query, best first."""
        pooled = [c for g in self.generators for c in g.generate(query)]
        if self.ranker is not None and pooled:
            pooled = self.ranker.rank(query, pooled)
        return top_k(pooled, self.max_rank)

    def __call__(self, queries: Iterable[MoleculeQuery]) -> dict[str, list[str]]:
        """Ranked SMILES per ``molecule_id``; never empty."""
        out: dict[str, list[str]] = {}
        for query in queries:
            ranked = self.candidates_for(query)
            out[query.molecule_id] = [c.smiles for c in ranked] or [self.fallback_smiles]
        return out
