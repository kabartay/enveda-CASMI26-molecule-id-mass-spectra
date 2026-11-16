"""COCONUT adapter: an external pool of natural-product structures, keyed like the training data.

COCONUT (https://coconut.naturalproducts.net, CC0) ships one row per entry, with salts and stereo
variants as separate rows. The cache keeps the parent molecule of each row (largest fragment,
uncharged), computes the competition's metric key, formula and monoisotopic mass with the same RDKit
code as the training cache, and keeps one row per metric key. Building it keys ~740k SMILES, so it is
done once and stored in ``data/cache/coconut.parquet``.
"""

from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import polars as pl
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi.adapters.rdkit_structures import formula_and_mass, ik14

SCHEMA = {
    "key": pl.String,
    "smiles": pl.String,
    "formula": pl.String,
    "monoisotopic_mass": pl.Float64,
    "np_likeness": pl.Float64,
    "annotation_level": pl.Int64,
    "n_entries": pl.UInt32,
    "identifier": pl.String,
}
"""Columns of the cache, one row per metric key."""

_LARGEST = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()


def parent_smiles(smiles: str) -> str | None:
    """Canonical SMILES of the largest fragment of ``smiles``, neutralised where possible.

    Returns:
        The parent's SMILES, or ``None`` when ``smiles`` does not parse.
    """
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        parent = _UNCHARGER.uncharge(_LARGEST.choose(mol))
        return Chem.MolToSmiles(parent)
    except (ValueError, RuntimeError):
        return None


def describe(smiles: str) -> tuple[str | None, str | None, str | None, float | None]:
    """Parent SMILES, metric key, formula and mass of one COCONUT SMILES (``None`` where it fails)."""
    parent = parent_smiles(smiles)
    if parent is None:
        return None, None, None, None
    fm = formula_and_mass(parent)
    return parent, ik14(parent), fm[0] if fm else None, fm[1] if fm else None


def build(csv_path: str | Path, out_path: str | Path, workers: int = 6) -> tuple[pl.DataFrame, int, int]:
    """Key every row of a COCONUT CSV export and write one row per metric key to ``out_path``.

    Rows sharing a key keep the best-curated entry (highest ``annotation_level``, then highest
    NP-likeness); ``n_entries`` counts the rows that share it (stereo variants, salts, duplicates).

    Args:
        csv_path: COCONUT ``coconut_csv*.csv`` (needs ``identifier``, ``canonical_smiles``,
            ``np_likeness`` and ``annotation_level``).
        out_path: Parquet file to write.
        workers: Processes used for RDKit keying.

    Returns:
        The cache table, the number of input rows and the number of rows without a key.
    """
    rows = pl.read_csv(
        csv_path,
        columns=["identifier", "canonical_smiles", "np_likeness", "annotation_level"],
        schema_overrides={"np_likeness": pl.Float64, "annotation_level": pl.Int64},
    )
    smiles = rows["canonical_smiles"].to_list()
    if workers <= 1:
        described = [describe(s) for s in smiles]
    else:
        with get_context("spawn").Pool(workers) as pool:
            described = list(pool.imap(describe, smiles, chunksize=256))
    keyed = rows.with_columns(
        pl.DataFrame(described, schema=["smiles", "key", "formula", "monoisotopic_mass"], orient="row")
    )
    unkeyed = keyed["key"].null_count()
    table = (
        keyed.drop_nulls(["key", "monoisotopic_mass"])
        .sort(["annotation_level", "np_likeness"], descending=True, nulls_last=True)
        .group_by("key", maintain_order=True)
        .agg(
            pl.first("smiles", "formula", "monoisotopic_mass", "np_likeness", "annotation_level", "identifier"),
            pl.len().alias("n_entries"),
        )
        .select(list(SCHEMA))
        .cast(SCHEMA)
        .sort("monoisotopic_mass")
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out_path)
    return table, rows.height, unkeyed
