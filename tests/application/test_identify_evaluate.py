import numpy as np

from casmi.application.evaluate import Evaluation, adoption_rule, build_holdout, evaluate
from casmi.application.identify import FALLBACK_SMILES, IdentifyMolecules
from casmi.domain.candidates import Candidate
from casmi.domain.folds import fold_of
from casmi.domain.spectrum import MoleculeQuery, ReferenceSpectrum, Spectrum, Structure


class UpperKeyer:
    """Fake StructureKeyer: letters are 'SMILES', case is ignored, anything else does not parse."""

    def key(self, smiles):
        return smiles.upper() if smiles.isalpha() else None


def _spectrum(i):
    return Spectrum(str(i), np.array([1.0]), np.array([1.0]), 100.0, "[M+H]+", "positive")


class FixedGenerator:
    def __init__(self, items):
        self.items = items

    def generate(self, query):
        return [Candidate(s, UpperKeyer().key(s), score) for s, score in self.items]


class ReverseRanker:
    def rank(self, query, candidates):
        return [Candidate(c.smiles, c.key, -c.score) for c in candidates]


def test_identify_pools_ranks_dedupes_and_falls_back():
    q = MoleculeQuery("m1", (_spectrum(0),))
    pipe = IdentifyMolecules([FixedGenerator([("a", 1.0), ("A", 0.5)]), FixedGenerator([("b", 0.1)])])
    assert pipe([q]) == {"m1": ["a", "b"]}
    reranked = IdentifyMolecules([FixedGenerator([("a", 1.0), ("b", 0.1)])], ReverseRanker())
    assert reranked([q]) == {"m1": ["b", "a"]}
    assert IdentifyMolecules([])([q]) == {"m1": [FALLBACK_SMILES]}


def test_evaluate_with_port():
    assert evaluate({"m1": "a", "m2": "b"}, {"m1": ["x1", "A"]}, UpperKeyer()).mrr == 0.25


def test_build_holdout_groups_by_structure_in_requested_folds():
    keys = [f"KEY{i}" for i in range(40)]
    refs = [ReferenceSpectrum(_spectrum(i), Structure(k.lower(), k), "lib") for i, k in enumerate(keys * 2)]
    holdout = build_holdout(refs, [0])
    expected = sorted(k for k in keys if fold_of(k) == 0)
    assert [q.molecule_id for q in holdout.queries] == expected
    assert all(len(q.spectra) == 2 for q in holdout.queries)
    assert holdout.answers[expected[0]] == expected[0].lower()


def test_adoption_rule_needs_every_fold():
    current = Evaluation({"a": 0.0, "b": 0.0, "c": 0.5, "d": 0.5}, 0.25)
    folds = {"a": 0, "b": 0, "c": 1, "d": 1}
    assert adoption_rule(current, Evaluation(dict.fromkeys(current.rr, 1.0), 1.0), folds).adopt
    decision = adoption_rule(current, Evaluation({"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.5}, 0.625), folds)
    assert not decision.adopt
    assert decision.per_fold[1] < 0


def test_build_holdout_filters_adducts_base_peak_and_caps_queries():
    keys = [f"KEY{i}" for i in range(60)]
    refs = []
    for i, k in enumerate(keys):
        refs.append(ReferenceSpectrum(_spectrum(i), Structure(k.lower(), k), "lib"))
        odd = Spectrum(f"x{i}", np.array([1.0]), np.array([1.0]), 100.0, "[2M+H]+", "positive")
        weak = Spectrum(
            f"w{i}", np.array([1.0]), np.array([1.0]), 100.0, "[M+H]+", "positive", base_peak_intensity=10.0
        )
        refs += [
            ReferenceSpectrum(odd, Structure(k.lower(), k), "lib"),
            ReferenceSpectrum(weak, Structure(k.lower(), k), "lib"),
        ]
    holdout = build_holdout(refs, [0], adducts={"[M+H]+"}, min_base_peak=1000.0, max_queries=3)
    assert len(holdout.queries) == 3
    assert all(len(q.spectra) == 1 and q.spectra[0].adduct == "[M+H]+" for q in holdout.queries)
    assert set(holdout.answers) == set(holdout.folds) == {q.molecule_id for q in holdout.queries}


def test_evaluation_recall_and_subset():
    result = Evaluation({"a": 1.0, "b": 0.0, "c": 0.5}, 0.5)
    assert result.recall == 2 / 3
    assert result.subset({"a", "b"}).mrr == 0.5
