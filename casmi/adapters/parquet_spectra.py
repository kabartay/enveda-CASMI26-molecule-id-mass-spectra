"""Parquet adapters: read query molecules and labelled reference spectra without loading 3 GB at once.

``train.parquet`` has 2.54 M rows in 21 row groups. References are streamed in record batches with
only the needed columns; filters run per batch, so memory stays at one batch plus what the caller keeps.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.domain.folds import fold_of
from casmi.domain.spectrum import MoleculeQuery, ReferenceSpectrum, Spectrum, Structure

SPECTRUM_COLUMNS = [
    "ms2_mzs",
    "ms2_normalized_intensities",
    "precursor_mz",
    "adduct",
    "ionization_mode",
    "collision_energy_ev",
    "base_peak_intensity",
    "instrument_type",
]
LABEL_COLUMNS = ["normalized_smiles", "inchikey14", "molecular_formula", "ingest_lib", "precursor_error_ppm"]


def _spectrum(row: dict, spectrum_id: str) -> Spectrum:
    return Spectrum(
        spectrum_id=spectrum_id,
        mz=np.asarray(row["ms2_mzs"] or (), dtype=np.float64),
        intensity=np.asarray(row["ms2_normalized_intensities"] or (), dtype=np.float64),
        precursor_mz=float(row["precursor_mz"]),
        adduct=row["adduct"],
        ionization_mode=row["ionization_mode"],
        collision_energy_ev=tuple(row["collision_energy_ev"] or ()),
        base_peak_intensity=row["base_peak_intensity"],
        instrument_type=row["instrument_type"],
    )


class ParquetQuerySource:
    """``QuerySource`` over ``test.parquet`` (or any file with ``molecule_id`` and ``spectrum_id``)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def queries(self) -> list[MoleculeQuery]:
        """One query per ``molecule_id``, in first-appearance order."""
        frame = pl.read_parquet(self.path, columns=["molecule_id", "spectrum_id", *SPECTRUM_COLUMNS])
        grouped: dict[str, list[Spectrum]] = {}
        for row in frame.iter_rows(named=True):
            grouped.setdefault(row["molecule_id"], []).append(_spectrum(row, row["spectrum_id"]))
        return [MoleculeQuery(m, tuple(s)) for m, s in grouped.items()]


@cache
def _fold(ik14: str) -> int:
    return fold_of(ik14)


class ParquetReferenceSource:
    """``ReferenceSource`` streaming ``train.parquet``.

    Training rows have no ``spectrum_id``; each gets ``train:<row index>`` so it can be traced back.

    Attributes:
        path: Parquet file.
        max_abs_ppm: Drop rows whose |precursor_error_ppm| exceeds this (None keeps all, including nulls).
        batch_size: Rows per record batch.
    """

    def __init__(self, path: str | Path, max_abs_ppm: float | None = None, batch_size: int = 50_000) -> None:
        self.path = Path(path)
        self.max_abs_ppm = max_abs_ppm
        self.batch_size = batch_size

    def references(
        self,
        *,
        libraries: Sequence[str] | None = None,
        ionization_mode: str | None = None,
        exclude_folds: Sequence[int] = (),
    ) -> Iterator[ReferenceSpectrum]:
        """Stream reference spectra that pass the filters."""
        excluded = set(exclude_folds)
        offset = 0
        for batch in pq.ParquetFile(self.path).iter_batches(
            batch_size=self.batch_size, columns=SPECTRUM_COLUMNS + LABEL_COLUMNS
        ):
            frame = pl.from_arrow(batch).with_row_index("_row", offset=offset)
            offset += batch.num_rows
            if libraries is not None:
                frame = frame.filter(pl.col("ingest_lib").is_in(list(libraries)))
            if ionization_mode is not None:
                frame = frame.filter(pl.col("ionization_mode") == ionization_mode)
            if self.max_abs_ppm is not None:
                frame = frame.filter(pl.col("precursor_error_ppm").abs() <= self.max_abs_ppm)
            for row in frame.iter_rows(named=True):
                if excluded and _fold(row["inchikey14"]) in excluded:
                    continue
                yield ReferenceSpectrum(
                    spectrum=_spectrum(row, f"train:{row['_row']}"),
                    structure=Structure(row["normalized_smiles"], row["inchikey14"], row["molecular_formula"]),
                    library=row["ingest_lib"],
                    precursor_error_ppm=row["precursor_error_ppm"],
                )
