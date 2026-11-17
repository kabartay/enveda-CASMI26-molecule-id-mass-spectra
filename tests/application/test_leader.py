"""Leader-safe ranker: a confident library match keeps rank 1."""

from __future__ import annotations

import numpy as np

from casmi.application.leader import LeaderSafeRanker
from casmi.domain.candidates import Candidate, top_k
from casmi.domain.spectrum import MoleculeQuery, Spectrum

QUERY = MoleculeQuery("q", (Spectrum("s", np.array([100.0]), np.array([1.0]), 200.0, "[M+H]+", "positive"),))


def _cands(cosine: float) -> list[Candidate]:
    return [
        Candidate("A", "A", 0.2, "library", {"library_cosine": cosine}),
        Candidate("A", "A", 0.1, "pool", {}),
        Candidate("B", "B", 0.9, "pool", {}),
        Candidate("C", "C", 0.5, "pool", {}),
    ]


def test_confident_match_takes_rank_one() -> None:
    ranked = top_k(LeaderSafeRanker(tau=0.8).rank(QUERY, _cands(0.85)))
    assert [c.key for c in ranked] == ["A", "B", "C"]


def test_weak_match_changes_nothing() -> None:
    ranked = top_k(LeaderSafeRanker(tau=0.8).rank(QUERY, _cands(0.5)))
    assert [c.key for c in ranked] == ["B", "C", "A"]


def test_empty_list() -> None:
    assert LeaderSafeRanker().rank(QUERY, []) == []
