"""Learned ranker on synthetic dumps where one feature reveals the answer."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.adapters import learned_ranker as lr
from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery, Spectrum


def _dump(n_molecules: int = 200, n_candidates: int = 20, seed: int = 0) -> pl.DataFrame:
    """Candidates whose generator score is noise; the answer has the highest frag_explained."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_molecules):
        answer = int(rng.integers(n_candidates))
        for c in range(n_candidates):
            rows.append(
                {
                    "molecule": f"m{m}",
                    "fold": m % 5,
                    "key": f"k{m}_{c}",
                    "source": "pool",
                    "score": float(rng.normal()),
                    "label": c == answer,
                    "frag_explained": float(rng.uniform(0.0, 0.5) + (0.5 if c == answer else 0.0)),
                }
            )
    return pl.DataFrame(rows)


def test_relative_features_fill_and_compare() -> None:
    rows = lr.with_relative_features(_dump(2, 3))
    assert set(lr.feature_names()) <= set(rows.columns)
    assert rows["analog_score"].sum() == 0.0  # absent feature filled with 0
    best = rows.group_by("molecule").agg(pl.col("frag_explained_gap").max())
    assert (best["frag_explained_gap"] == 0.0).all()


def test_cross_fold_learns_the_revealing_feature() -> None:
    rows = lr.cross_fold(_dump(), seeds=(0,))
    learned = lr.reciprocal_ranks(rows, "learned")
    noise = lr.reciprocal_ranks(rows, "score")
    assert np.mean(list(learned.values())) > 0.95
    assert np.mean(list(noise.values())) < 0.4


def test_reciprocal_ranks_zero_beyond_25() -> None:
    rows = pl.DataFrame(
        {"molecule": ["m"] * 30, "label": [i == 29 for i in range(30)], "s": [float(-i) for i in range(30)]}
    )
    assert lr.reciprocal_ranks(rows, "s") == {"m": 0.0}


def test_save_load_and_rank(tmp_path) -> None:
    models = lr.train(lr.with_relative_features(_dump(50)), seeds=(0,), rounds=20)
    lr.save(models, tmp_path)
    ranker = lr.LearnedRanker(lr.load(tmp_path))
    good = Candidate("C", "A", 0.0, "pool", {"frag_explained": 0.95})
    bad = Candidate("CC", "B", 1.0, "pool", {"frag_explained": 0.1})
    query = MoleculeQuery("q", (Spectrum("s", np.array([100.0]), np.array([1.0]), 200.0, "[M+H]+", "positive"),))
    out = {c.key: c.score for c in ranker.rank(query, [good, bad])}
    assert out["A"] > out["B"]


def test_load_refuses_other_features(tmp_path) -> None:
    lr.save(lr.train(lr.with_relative_features(_dump(20)), seeds=(0,), rounds=5), tmp_path)
    (tmp_path / "features.json").write_text('["other"]')
    with pytest.raises(ValueError):
        lr.load(tmp_path)


def test_offline_leader_safe_pins_confident_match() -> None:
    rows = pl.DataFrame(
        {
            "molecule": ["a", "a", "a", "b", "b"],
            "library_cosine": [0.9, 0.0, 0.3, 0.5, 0.0],
            "learned": [0.1, 0.8, 0.5, 0.1, 0.8],
        }
    )
    out = lr.leader_safe(rows, "learned", tau=0.8)["leader_safe"].to_list()
    assert out[0] > out[1] > out[2]  # molecule a: the 0.9 match pinned
    assert out[3:] == [0.1, 0.8]  # molecule b: 0.5 below tau, unchanged


def test_dropping_the_revealing_feature_removes_its_signal(tmp_path) -> None:
    names = lr.feature_names(drop=["frag_explained", "score"])
    assert "frag_explained" not in names and "frag_explained_gap" not in names and "score_rank" not in names
    rows = lr.cross_fold(_dump(), seeds=(0,), drop=["frag_explained"])
    assert np.mean(list(lr.reciprocal_ranks(rows, "learned").values())) < 0.4
    models = lr.train(lr.with_relative_features(_dump(20)), seeds=(0,), rounds=5, drop=["frag_explained"])
    lr.save(models, tmp_path)
    assert lr.load(tmp_path)[0].feature_name() == lr.feature_names(drop=["frag_explained"])


def test_unknown_dropped_feature_is_refused() -> None:
    with pytest.raises(ValueError):
        lr.feature_names(drop=["no_such_feature"])


def test_tied_values_share_a_rank_by_default() -> None:
    rows = pl.DataFrame({"molecule": ["m"] * 3, "source": ["pool"] * 3, "score": [3.0, 2.0, 1.0], "label": [0, 0, 1]})
    ranks = lr.with_relative_features(rows)["fp_ll_rank"].to_list()
    assert ranks == [1.0, 1.0, 1.0]  # absent fp_ll is constant: its rank must not echo the score order
    assert lr.with_relative_features(rows, "ordinal")["fp_ll_rank"].to_list() == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        lr.with_relative_features(rows, "dense")


def test_saved_tie_rule_round_trips_and_old_rankers_read_ordinal(tmp_path) -> None:
    models = lr.train(lr.with_relative_features(_dump(20)), seeds=(0,), rounds=5)
    lr.save(models, tmp_path / "new")
    assert lr.load_ties(tmp_path / "new") == "min"
    lr.save(models, tmp_path / "old", ties="ordinal")
    (tmp_path / "old" / "ranker.json").unlink()
    assert lr.load_ties(tmp_path / "old") == "ordinal"
