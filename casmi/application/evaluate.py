"""Use cases: build held-out validation queries, score predictions, decide whether to adopt a change."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from casmi.application.ports import StructureKeyer
from casmi.domain.folds import fold_of
from casmi.domain.scoring import PairedGain, mean_rr, paired_bootstrap, per_molecule_rr
from casmi.domain.spectrum import MoleculeQuery, ReferenceSpectrum


@dataclass(frozen=True, slots=True)
class HoldoutSet:
    """Validation queries built from held-out reference spectra.

    Attributes:
        queries: One query per held-out structure (``molecule_id`` = InChIKey14).
        answers: ``molecule_id`` to answer SMILES.
        folds: ``molecule_id`` to fold index.
    """

    queries: list[MoleculeQuery]
    answers: dict[str, str]
    folds: dict[str, int]


def build_holdout(references: Iterable[ReferenceSpectrum], folds: Sequence[int]) -> HoldoutSet:
    """Group the reference spectra of structures in ``folds`` into one query per structure."""
    wanted = set(folds)
    spectra: dict[str, list] = defaultdict(list)
    answers: dict[str, str] = {}
    for ref in references:
        ik14 = ref.structure.ik14
        if fold_of(ik14) not in wanted:
            continue
        spectra[ik14].append(ref.spectrum)
        answers.setdefault(ik14, ref.structure.smiles)
    queries = [MoleculeQuery(m, tuple(s)) for m, s in sorted(spectra.items())]
    return HoldoutSet(queries, answers, {m: fold_of(m) for m in answers})


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Scores of one pipeline on a validation set.

    Attributes:
        rr: Reciprocal rank per molecule.
        mrr: Mean reciprocal rank.
    """

    rr: dict[str, float]
    mrr: float


def evaluate(
    answers: Mapping[str, str],
    predictions: Mapping[str, Sequence[str]],
    keyer: StructureKeyer,
) -> Evaluation:
    """Score predictions against answers with the competition rule.

    ``answers`` values may hold several accepted SMILES separated by commas, as the official key does.
    """
    accepted: dict[str, set[str]] = {}
    for m, answer in answers.items():
        keys = {k for k in map(keyer.key, answer.split(",")) if k}
        if not keys:
            raise ValueError(f"answer for {m} does not parse: {answer!r}")
        accepted[m] = keys
    guess_keys = {m: [keyer.key(s) for s in guesses] for m, guesses in predictions.items()}
    rr = per_molecule_rr(accepted, guess_keys)
    return Evaluation(rr, mean_rr(rr))


@dataclass(frozen=True, slots=True)
class AdoptionDecision:
    """Outcome of the adoption rule for a proposed change.

    Attributes:
        overall: Paired gain over all molecules.
        per_fold: Mean gain per fold.
        adopt: True when the 95% interval is above zero and every fold gains.
    """

    overall: PairedGain
    per_fold: dict[int, float]
    adopt: bool


def adoption_rule(
    current: Evaluation,
    candidate: Evaluation,
    folds: Mapping[str, int],
    n_resamples: int = 2000,
    seed: int = 0,
) -> AdoptionDecision:
    """Apply the pre-registered rule: adopt only if CI > 0 and every fold improves."""
    overall = paired_bootstrap(current.rr, candidate.rr, n_resamples, seed)
    by_fold: dict[int, list[float]] = defaultdict(list)
    for m, base in current.rr.items():
        by_fold[folds[m]].append(candidate.rr[m] - base)
    per_fold = {f: sum(v) / len(v) for f, v in sorted(by_fold.items())}
    adopt = overall.significant and all(g > 0 for g in per_fold.values())
    return AdoptionDecision(overall, per_fold, adopt)
