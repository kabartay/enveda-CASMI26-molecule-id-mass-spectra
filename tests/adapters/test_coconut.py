"""COCONUT cache: parent molecules, metric keys and one row per key."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from casmi.adapters import coconut
from casmi.adapters.rdkit_structures import ik14

CSV = """identifier,canonical_smiles,np_likeness,annotation_level,name
CNP1,CCN,0.1,2,ethylamine
CNP2,Cl.CCN,0.2,4,ethylamine hydrochloride
CNP3,Oc1ccccn1,0.5,1,2-hydroxypyridine
CNP4,O=c1cccc[nH]1,0.4,3,2-pyridone
CNP5,not-a-smiles,0.0,5,broken
"""


@pytest.fixture
def table(tmp_path: Path) -> tuple[pl.DataFrame, int, int]:
    """The cache built from the five-row fixture, single process."""
    csv = tmp_path / "coconut.csv"
    csv.write_text(CSV)
    return coconut.build(csv, tmp_path / "coconut.parquet", workers=1)


def test_parent_drops_counter_ion() -> None:
    assert coconut.parent_smiles("Cl.CCN") == coconut.parent_smiles("CCN")


def test_parent_of_unparsable_is_none() -> None:
    assert coconut.parent_smiles("not-a-smiles") is None
    assert coconut.describe("not-a-smiles") == (None, None, None, None)


def test_one_row_per_metric_key(table: tuple[pl.DataFrame, int, int]) -> None:
    cache, n_rows, unkeyed = table
    assert n_rows == 5
    assert unkeyed == 1
    assert cache.height == 2  # ethylamine and its salt; the two pyridone tautomers
    assert set(cache["key"]) == {ik14("CCN"), ik14("O=c1cccc[nH]1")}


def test_best_curated_entry_kept(table: tuple[pl.DataFrame, int, int]) -> None:
    cache, _, _ = table
    rows = {r["key"]: r for r in cache.iter_rows(named=True)}
    amine = rows[ik14("CCN")]
    assert amine["identifier"] == "CNP2"  # annotation level 4 beats 2
    assert amine["smiles"] == "CCN"  # but the parent, without HCl
    assert amine["n_entries"] == 2
    assert rows[ik14("O=c1cccc[nH]1")]["identifier"] == "CNP4"


def test_sorted_by_mass(table: tuple[pl.DataFrame, int, int]) -> None:
    cache, _, _ = table
    assert cache["monoisotopic_mass"].is_sorted()
    assert cache["monoisotopic_mass"][0] == pytest.approx(45.0578, abs=1e-3)
