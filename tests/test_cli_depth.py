"""Ranking depth and the fingerprint tier option from the command line."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest

from casmi.adapters.fingerprint_model import FingerprintMLP, FingerprintScorer
from casmi.adapters.fragments import FragmentScorer
from casmi.interfaces.cli import pool_ranker, tier_generator


def _model() -> FingerprintMLP:
    return FingerprintMLP.init(8, hidden=(4,))


def _depths(depth: int | None) -> tuple[int, int]:
    chain = pool_ranker(frag_weight=1.0, fp_model=_model(), depth=depth)
    frag = next(r for r in chain.rankers if isinstance(r, FragmentScorer))
    fp = next(r for r in chain.rankers if isinstance(r, FingerprintScorer))
    return frag.top_n, fp.top_n


def test_default_depths_are_the_shipped_ones() -> None:
    assert _depths(None) == (100, 200)


def test_rank_depth_sets_both_scorers() -> None:
    assert _depths(300) == (300, 300)


def test_fingerprint_tier_needs_a_model() -> None:
    args = argparse.Namespace(tier_top_n=100, tier_fp_top_n=50)
    pool = argparse.Namespace(pool=argparse.Namespace(keys=[]), proposable=np.array([], dtype=bool))
    with pytest.raises(SystemExit):
        tier_generator(Path(__file__), pool, 7.0, 1.5, args, None)  # type: ignore[arg-type]
