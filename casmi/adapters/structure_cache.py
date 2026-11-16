"""Structure cache: metric key, formula and monoisotopic mass for every training SMILES.

Computing the metric key (tautomer canonicalisation) for 277,566 training SMILES takes ~23 CPU
minutes, so it is done once and stored in ``data/cache/structure_keys.parquet``. Readers look keys up
by ``normalized_smiles`` instead of trusting the shipped ``inchikey14`` column, which is not
tautomer-canonical (1.6% of training SMILES differ, docs/DATA.md).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import polars as pl

from casmi.adapters.rdkit_structures import formula_and_mass, ik14

SCHEMA = {
    "normalized_smiles": pl.String,
    "key": pl.String,
    "formula": pl.String,
    "monoisotopic_mass": pl.Float64,
    "shipped_ik14": pl.String,
}


def _describe(smiles: str) -> tuple[str, str | None, str | None, float | None]:
    fm = formula_and_mass(smiles)
    return smiles, ik14(smiles), fm[0] if fm else None, fm[1] if fm else None


def describe_all(smiles: Iterable[str], workers: int = 1, chunksize: int = 256) -> list[tuple]:
    """Key, formula and mass for each SMILES, in input order, using ``workers`` processes."""
    smiles = list(smiles)
    if workers <= 1:
        return [_describe(s) for s in smiles]
    with get_context("spawn").Pool(workers) as pool:
        return list(pool.imap(_describe, smiles, chunksize=chunksize))


def build(train_path: str | Path, out_path: str | Path, workers: int = 6) -> pl.DataFrame:
    """Build the cache from the unique ``normalized_smiles`` of ``train_path`` and write it.

    Returns:
        The cache table (columns in ``SCHEMA``).
    """
    pairs = (
        pl.scan_parquet(train_path)
        .select("normalized_smiles", pl.col("inchikey14").alias("shipped_ik14"))
        .unique("normalized_smiles", keep="first", maintain_order=True)
        .collect()
    )
    rows = describe_all(pairs["normalized_smiles"].to_list(), workers)
    table = pl.DataFrame(rows, schema=list(SCHEMA)[:4], orient="row").with_columns(
        pairs["shipped_ik14"].alias("shipped_ik14")
    )
    table = table.cast(SCHEMA)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out_path)
    return table


@dataclass(frozen=True, slots=True)
class StructureInfo:
    """Cached facts about one SMILES."""

    key: str | None
    formula: str | None
    monoisotopic_mass: float | None


class StructureCache:
    """Lookup of ``normalized_smiles`` to its cached metric key, formula and mass."""

    def __init__(self, table: pl.DataFrame) -> None:
        self._info = {
            s: StructureInfo(k, f, m)
            for s, k, f, m in table.select("normalized_smiles", "key", "formula", "monoisotopic_mass").iter_rows()
        }

    @classmethod
    def load(cls, path: str | Path) -> StructureCache:
        """Read a cache written by ``build``."""
        return cls(pl.read_parquet(path))

    def __len__(self) -> int:
        return len(self._info)

    def get(self, smiles: str) -> StructureInfo | None:
        """Cached facts for ``smiles``, or ``None`` if it was not in the training file."""
        return self._info.get(smiles)
