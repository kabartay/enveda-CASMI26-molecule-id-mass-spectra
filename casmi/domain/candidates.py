"""Candidate structures and the ranked list submitted for one molecule."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

MAX_RANK = 25


@dataclass(frozen=True, slots=True)
class Candidate:
    """A proposed structure for a query molecule.

    Attributes:
        smiles: Structure as SMILES.
        key: Identity key (InChIKey14 under the competition's canonicalisation); ``None`` if unparsable.
        score: Higher is better; set by a generator, replaced by a ranker.
        source: Where the candidate came from (``library``, ``pubchem``, ...).
        features: Numeric evidence for a learned ranker.
    """

    smiles: str
    key: str | None
    score: float = 0.0
    source: str = ""
    features: dict[str, float] = field(default_factory=dict)


def merge_by_key(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Collapse candidates that share a key, keeping the highest-scoring one per key.

    Candidates without a key are dropped: they can never match the answer.
    """
    best: dict[str, Candidate] = {}
    for cand in candidates:
        if cand.key is None:
            continue
        kept = best.get(cand.key)
        if kept is None or cand.score > kept.score:
            best[cand.key] = cand
    return list(best.values())


def top_k(candidates: Iterable[Candidate], k: int = MAX_RANK) -> list[Candidate]:
    """Best ``k`` candidates with distinct keys, by descending score (stable on ties).

    Only the first correct guess scores, so a repeated key wastes a slot.
    """
    return sorted(merge_by_key(candidates), key=lambda c: -c.score)[:k]
