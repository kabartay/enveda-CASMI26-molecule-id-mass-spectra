"""Finishing policies: the tail prior keeps rank 1; variants parse and chain."""

from __future__ import annotations

import numpy as np
import pytest

from casmi.application.finishing import DemoteKeys, TailPriorRanker, Variant, by_order, parse_variant
from casmi.domain.candidates import Candidate, top_k
from casmi.domain.spectrum import MoleculeQuery, Spectrum

QUERY = MoleculeQuery("q", (Spectrum("s", np.array([100.0]), np.array([1.0]), 200.0, "[M+H]+", "positive"),))


def _cands() -> list[Candidate]:
    return [
        Candidate("A", "A", 4.0, "pool", {"pop": 0.0}),
        Candidate("B", "B", 3.0, "pool", {"pop": 0.0}),
        Candidate("C", "C", 2.0, "pool", {"pop": 0.0}),
        Candidate("D", "D", 1.0, "pool", {"pop": 9.0}),
        Candidate("E", "E", 0.0, "library", {}),
    ]


def test_by_order_restates_order() -> None:
    assert [c.score for c in by_order(_cands())] == [4.0, 3.0, 2.0, 1.0, 0.0]


def test_tail_prior_never_moves_the_leader() -> None:
    cands = _cands()
    cands[0] = Candidate("A", "A", 4.0, "pool", {"pop": -100.0})
    ranked = top_k(TailPriorRanker(1.0, "pop").rank(QUERY, cands))
    assert ranked[0].key == "A"
    assert ranked[1].key == "D"


def test_tail_prior_depth_limits_who_moves() -> None:
    ranked = top_k(TailPriorRanker(1.0, "pop", depth=3).rank(QUERY, _cands()))
    assert [c.key for c in ranked] == ["A", "B", "C", "D", "E"]


def test_zero_weight_keeps_order() -> None:
    ranked = top_k(TailPriorRanker(0.0, "pop").rank(QUERY, _cands()))
    assert [c.key for c in ranked] == ["A", "B", "C", "D", "E"]


def test_variant_chain_pins_then_reorders_tail() -> None:
    cands = [*_cands(), Candidate("F", "F", -1.0, "library", {"library_cosine": 0.95})]
    ranked = top_k(Variant("v", leader_tau=0.9, tail_weight=1.0, tail_feature="pop").ranker().rank(QUERY, cands))
    assert ranked[0].key == "F"
    assert ranked[1].key == "D"


def test_demote_moves_keys_last_rank_one_included() -> None:
    ranked = top_k(DemoteKeys(frozenset({"A", "C"})).rank(QUERY, _cands()))
    assert [c.key for c in ranked] == ["B", "D", "E", "A", "C"]


def test_parse_variant() -> None:
    v = parse_variant("lead:tau=0.8:tail=0.15:feat=tier_popularity:lam=0.35:e180=1")
    assert v == Variant("lead", 0.8, 0.15, "tier_popularity", 0.35, True)
    assert parse_variant("base") == Variant("base")


@pytest.mark.parametrize("spec", [":tau=0.8", "x:speed=1"])
def test_parse_variant_rejects(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_variant(spec)
