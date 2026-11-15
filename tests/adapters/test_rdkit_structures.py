"""The keyer must agree with the doctest cases of the official metric notebook
(``metric/casmi-mean-reciprocal-rank``), copied here by hand."""

import pytest

from casmi.adapters.rdkit_structures import RdkitKeyer, formula_and_mass, ik14
from casmi.application.evaluate import evaluate

KEYER = RdkitKeyer()


def test_rank_positions():
    answers = {"m_1": "CCO", "m_2": "c1ccccc1"}
    assert evaluate(answers, {"m_1": ["CCO", "CC(=O)O"], "m_2": ["CC(=O)O", "c1ccccc1"]}, KEYER).mrr == 0.75


def test_only_first_hit_counts():
    answers = {"m_1": "CCO", "m_2": "c1ccccc1"}
    assert evaluate(answers, {"m_1": ["CC(=O)O"], "m_2": ["c1ccccc1"] * 3}, KEYER).mrr == 0.5


def test_stereo_is_free():
    assert ik14("C[C@H](N)C(=O)O") == ik14("CC(N)C(=O)O")


def test_stereo_pinned_tautomer_regression():
    assert ik14("C=C(C)C1CCC2CCC(=O)C=C2C1") == ik14("C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1")


def test_glucose_example_from_evaluation_page():
    assert ik14("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O") == ik14("OCC1OC(O)C(O)C(O)C1O") == "WQZGKKKJIJFFOK"


def test_multiple_accepted_answers_and_garbage():
    assert evaluate({"m_1": "CCO,c1ccccc1"}, {"m_1": ["not smiles", "c1ccccc1"]}, KEYER).mrr == 0.5
    assert ik14("not a smiles") is None


def test_formula_and_mass():
    formula, mass = formula_and_mass("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
    assert formula == "C8H10N4O2"
    assert mass == pytest.approx(194.080376, abs=1e-5)


@pytest.mark.data
def test_training_labels_key_to_their_inchikey14(data_dir):
    """Agreement rate between our key and the shipped ``inchikey14`` on 2,000 training structures.

    Not 100%: the shipped column is the plain InChIKey14, ours is taken after tautomer
    canonicalisation (the metric's rule). The rate is recorded in docs/DATA.md.
    """
    import polars as pl

    frame = (
        pl.scan_parquet(data_dir / "train.parquet")
        .select("normalized_smiles", "inchikey14")
        .unique("inchikey14")
        .head(2000)
        .collect()
    )
    same = sum(ik14(s) == k for s, k in frame.iter_rows())
    assert same / frame.height > 0.9
