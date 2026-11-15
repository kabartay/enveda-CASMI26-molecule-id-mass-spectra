"""The local scorer must agree with the cases in the official metric notebook's doctests."""

from casmi.metric import dedupe, ik14, mrr


def test_rank_positions():
    solution = {"m_1": "CCO", "m_2": "c1ccccc1"}
    assert mrr(solution, {"m_1": ["CCO", "CC(=O)O"], "m_2": ["CC(=O)O", "c1ccccc1"]}) == 0.75


def test_only_first_hit_counts_and_missing_scores_zero():
    solution = {"m_1": "CCO", "m_2": "c1ccccc1"}
    assert mrr(solution, {"m_2": ["c1ccccc1"] * 3}) == 0.5


def test_stereo_is_free():
    assert ik14("C[C@H](N)C(=O)O") == ik14("CC(N)C(=O)O")


def test_stereo_pinned_tautomer_regression():
    # From the metric notebook: stripping stereo before tautomer canonicalisation makes these match.
    assert ik14("C=C(C)C1CCC2CCC(=O)C=C2C1") == ik14("C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1")


def test_glucose_example_from_evaluation_page():
    assert ik14("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O") == ik14("OCC1OC(O)C(O)C(O)C1O")


def test_multiple_accepted_answers():
    assert mrr({"m_1": "CCO,c1ccccc1"}, {"m_1": ["CC", "c1ccccc1"]}) == 0.5


def test_dedupe_drops_same_key_and_garbage():
    assert dedupe(["CCO", "OCC", "not a smiles", "CC"]) == ["CCO", "CC"]
