"""PubChemLite for Exposomics (Schymanski et al., J. Cheminform. 13, 19 (2021); Zenodo, CC BY 4.0).

About 470k PubChem structures with annotation in exposomics-relevant categories, already collapsed by
InChIKey first block, with PubMed and patent counts from the PubChem FTP files. Used two ways: as extra
candidates (class-2 structures outside COCONUT) and as a popularity prior (documented compounds are
measured more often).

Keys: the file's ``FirstBlock`` (InChIKey first block) stands in for the metric key; the two differ for
tautomers (1.6% of training SMILES), so a few structures may join the wrong row or none.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

DEFAULT_CSV = Path("data/external/pubchemlite/PubChemLite_exposomics_20260925.csv")


def load(csv_path: str | Path = DEFAULT_CSV) -> pl.DataFrame:
    """One row per InChIKey first block: key, SMILES, monoisotopic mass and the three counts.

    A ``.parquet`` path is read as a table already written by ``load`` (the slim copy shipped to Kaggle).
    """
    if Path(csv_path).suffix == ".parquet":
        return pl.read_parquet(csv_path)
    return (
        pl.read_csv(
            csv_path,
            columns=["FirstBlock", "SMILES", "MonoisotopicMass", "PubMed_Count", "Patent_Count", "AnnoTypeCount"],
            schema_overrides={"PubMed_Count": pl.Int64, "Patent_Count": pl.Int64, "AnnoTypeCount": pl.Int64},
        )
        .rename(
            {
                "FirstBlock": "key",
                "SMILES": "smiles",
                "MonoisotopicMass": "monoisotopic_mass",
                "PubMed_Count": "pubmed_count",
                "Patent_Count": "patent_count",
                "AnnoTypeCount": "annotation_types",
            }
        )
        .drop_nulls(["key", "smiles", "monoisotopic_mass"])
        .with_columns(pl.col("pubmed_count", "patent_count", "annotation_types").fill_null(0))
        .unique("key", keep="first", maintain_order=True)
    )
