import pytest

from casmi.domain.candidates import Candidate, top_k
from casmi.domain.folds import fold_of
from casmi.domain.scoring import mean_rr, paired_bootstrap, per_molecule_rr, reciprocal_rank


def test_top_k_dedupes_by_key_keeping_best_and_drops_unkeyed():
    cands = [
        Candidate("a", "K1", 0.2),
        Candidate("b", "K1", 0.9),
        Candidate("c", None, 5.0),
        Candidate("d", "K2", 0.5),
    ]
    assert [c.smiles for c in top_k(cands)] == ["b", "d"]
    assert len(top_k([Candidate(str(i), str(i), i) for i in range(40)])) == 25


def test_reciprocal_rank_rules():
    assert reciprocal_rank(["A", "B"], {"B"}) == 0.5
    assert reciprocal_rank([None, "B", "B"], {"B"}) == 0.5
    assert reciprocal_rank(["X"] * 25 + ["B"], {"B"}) == 0.0


def test_missing_prediction_scores_zero():
    rr = per_molecule_rr({"m1": {"A"}, "m2": {"B"}}, {"m1": ["A"]})
    assert rr == {"m1": 1.0, "m2": 0.0}
    assert mean_rr(rr) == 0.5


def test_paired_bootstrap():
    current = {f"m{i}": 0.0 for i in range(50)}
    gain = paired_bootstrap(current, dict.fromkeys(current, 1.0))
    assert gain.mean_gain == 1.0
    assert gain.significant
    with pytest.raises(ValueError):
        paired_bootstrap(current, {"other": 1.0})


def test_folds_are_stable_and_balanced():
    assert fold_of("WQZGKKKJIJFFOK") == fold_of("WQZGKKKJIJFFOK")
    counts = [0] * 5
    for i in range(5000):
        counts[fold_of(f"KEY{i:010d}")] += 1
    assert min(counts) > 900
