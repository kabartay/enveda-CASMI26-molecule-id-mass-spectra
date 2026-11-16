"""Spectrum entities: a measured MS/MS spectrum, a molecule to identify, and a labelled reference."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class Structure:
    """A labelled chemical structure.

    Attributes:
        smiles: Structure as SMILES (the training label is RDKit-standardised).
        ik14: First block of the InChIKey; the competition's identity key.
        formula: Molecular formula of the neutral structure, if known.
        monoisotopic_mass: Neutral monoisotopic mass in Da, if known.
    """

    smiles: str
    ik14: str
    formula: str | None = None
    monoisotopic_mass: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Spectrum:
    """One MS/MS spectrum as stored in the competition parquet files.

    Peaks are two aligned arrays, sorted by m/z, with the base peak normalised to 1.0.

    Attributes:
        spectrum_id: Unique id (test files); training rows get a synthetic id.
        mz: Fragment m/z values, float64, ascending.
        intensity: Intensities aligned with ``mz``.
        precursor_mz: Measured precursor m/z.
        adduct: Standardised adduct string, e.g. ``[M+H]+``.
        ionization_mode: ``positive`` or ``negative``.
        collision_energy_ev: Collision energies in eV; several values mean a merged acquisition.
        base_peak_intensity: Raw base-peak intensity, or ``None`` when the source shipped normalised data.
        instrument_type: Instrument description as recorded.
    """

    spectrum_id: str
    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float
    adduct: str
    ionization_mode: str
    collision_energy_ev: tuple[float, ...] = ()
    base_peak_intensity: float | None = None
    instrument_type: str | None = None

    def __post_init__(self) -> None:
        if self.mz.shape != self.intensity.shape:
            raise ValueError(f"{self.spectrum_id}: mz and intensity lengths differ")

    @property
    def n_peaks(self) -> int:
        """Number of fragment peaks."""
        return int(self.mz.size)


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceSpectrum:
    """A training spectrum with its known structure.

    Attributes:
        spectrum: The measured spectrum.
        structure: The labelled structure.
        library: Source library (``ingest_lib``).
        precursor_error_ppm: Error between measured and implied precursor m/z; a label-quality signal.
    """

    spectrum: Spectrum
    structure: Structure
    library: str
    precursor_error_ppm: float | None = None


@dataclass(frozen=True, slots=True)
class MoleculeQuery:
    """A molecule to identify: every spectrum measured for one ``molecule_id``.

    The competition scores one ranked list per molecule, so all evidence is aggregated here.
    """

    molecule_id: str
    spectra: tuple[Spectrum, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.spectra:
            raise ValueError(f"{self.molecule_id}: a query needs at least one spectrum")
