"""Pool prior weights from the command line."""

from __future__ import annotations

import argparse

import pytest

from casmi.adapters.pool_retrieval import PriorWeights
from casmi.interfaces.cli import prior_weights


def test_prior_overrides_apply_after_popularity() -> None:
    args = argparse.Namespace(popularity_weight=0.1, prior=["annotation=0", "entries=0"])
    assert prior_weights(args) == PriorWeights(popularity=0.1, annotation=0.0, entries=0.0)
    assert prior_weights(argparse.Namespace(popularity_weight=0.0, prior=None)) == PriorWeights()


@pytest.mark.parametrize("bad", ["fame=0", "annotation"])
def test_prior_refuses_unknown_or_malformed(bad: str) -> None:
    with pytest.raises(SystemExit):
        prior_weights(argparse.Namespace(popularity_weight=0.0, prior=[bad]))
