"""RDKit adapter: the competition's structure identity key, plus formula and mass helpers.

``key`` reproduces ``canonicalize_smiles_to_ik14`` from the official metric notebook
(``metric/casmi-mean-reciprocal-rank``): strip stereochemistry, canonicalise the tautomer with
``TautomerEnumerator``, take the first 14 characters of the InChIKey. The answer key was built with
RDKit 2026.03.3 and canonical tautomers change between releases, so the version is checked.
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

RDLogger.DisableLog("rdApp.*")

METRIC_RDKIT_VERSION = "2026.03.3"
if rdkit.__version__ != METRIC_RDKIT_VERSION:
    warnings.warn(
        f"RDKit {rdkit.__version__} differs from the metric's {METRIC_RDKIT_VERSION}; keys may not match Kaggle's",
        stacklevel=1,
    )

_TAUTOMER = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=2_000_000)
def ik14(smiles: str) -> str | None:
    """Tautomer-canonical, stereo-free InChIKey14 of ``smiles``, or ``None`` if it does not parse."""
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


def formula_and_mass(smiles: str) -> tuple[str, float] | None:
    """Molecular formula and monoisotopic mass (Da) of ``smiles``, or ``None`` if it does not parse."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    return CalcMolFormula(mol), CalcExactMolWt(mol)


class RdkitKeyer:
    """``StructureKeyer`` implemented with the official canonicalisation."""

    def key(self, smiles: str) -> str | None:
        """Identity key of ``smiles``."""
        return ik14(smiles)
