"""Local copy of the CASMI 2026 scoring rule (MRR@25 on tautomer-canonical InChIKey14).

Mirrors the official metric notebook (``metric/casmi-mean-reciprocal-rank``, saved under
``refs/metric/``) so local validation scores the same way Kaggle does:

1. parse the SMILES with RDKit (pinned to 2026.03.3, as the metric is),
2. strip stereochemistry *before* tautomer canonicalisation (a stereocentre can pin a double
   bond and change the canonical tautomer),
3. canonicalise the tautomer with ``rdMolStandardize.TautomerEnumerator``,
4. compare the first 14 characters of the InChIKey.

Each molecule scores ``1 / rank`` of its first matching guess, or 0. A solution entry may hold
several accepted answers separated by commas.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

MAX_RANK = 25
_TAUTOMER = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=1_000_000)
def ik14(smiles: str) -> str | None:
    """Return the metric's InChIKey14 for ``smiles``, or ``None`` if RDKit cannot parse it.

    Args:
        smiles: A SMILES string.

    Returns:
        The first block of the InChIKey of the stereo-stripped canonical tautomer.
    """
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        key = Chem.MolToInchiKey(_TAUTOMER.Canonicalize(mol))
        return key[:14] if key else None
    except (ValueError, RuntimeError, TypeError):
        return None


def reciprocal_rank(guesses: Sequence[str], accepted: set[str], max_rank: int = MAX_RANK) -> float:
    """Score one molecule: ``1 / rank`` of the first guess whose key is in ``accepted``.

    Args:
        guesses: Ranked SMILES, best first.
        accepted: Accepted InChIKey14 values for this molecule.
        max_rank: Guesses past this position are ignored.

    Returns:
        The reciprocal rank, or 0.0 when no guess matches.
    """
    for rank, smiles in enumerate(guesses[:max_rank], 1):
        if ik14(smiles) in accepted:
            return 1.0 / rank
    return 0.0


def mrr(
    solution: Mapping[str, str],
    submission: Mapping[str, Sequence[str]],
    max_rank: int = MAX_RANK,
) -> float:
    """Mean reciprocal rank over every molecule in ``solution``.

    Args:
        solution: ``molecule_id`` to answer SMILES (comma-separated when several are accepted).
        submission: ``molecule_id`` to ranked guesses. Missing molecules score 0.
        max_rank: Maximum number of guesses that count.

    Returns:
        MRR@``max_rank`` in [0, 1].
    """
    scores = []
    for molecule_id, answer in solution.items():
        accepted = {k for k in map(ik14, answer.split(",")) if k}
        if not accepted:
            raise ValueError(f"answer for {molecule_id} does not parse: {answer!r}")
        scores.append(reciprocal_rank(submission.get(molecule_id, ()), accepted, max_rank))
    return sum(scores) / len(scores)


def dedupe(guesses: Iterable[str], max_rank: int = MAX_RANK) -> list[str]:
    """Drop guesses that share an InChIKey14 with an earlier one, or do not parse.

    A repeated key can never score (only the first match counts), so it only wastes a slot.

    Args:
        guesses: Ranked SMILES, best first.
        max_rank: Length to truncate the result to.

    Returns:
        At most ``max_rank`` SMILES with distinct keys, order preserved.
    """
    seen: set[str] = set()
    out: list[str] = []
    for smiles in guesses:
        key = ik14(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(smiles)
        if len(out) == max_rank:
            break
    return out
