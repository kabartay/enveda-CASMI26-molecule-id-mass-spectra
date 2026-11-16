"""Reference library index: every usable training spectrum, cleaned once and sorted by structure mass.

Built in one streaming pass over ``train.parquet`` (``python -m casmi build-library-index``) and saved
to ``data/cache/library_index/``. Spectra are sorted by (ionisation mode, neutral structure mass), so
the references of a precursor's mass window are one contiguous slice, and their cleaned peaks are one
contiguous slice of the peak arrays.

The index always holds the whole library. Validation hides spectra with a boolean ``allowed`` mask
(``mask_excluding``) instead of rebuilding, so one build serves every fold.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.domain.folds import fold_of
from casmi.domain.peaks import CleaningConfig, clean_peaks
from casmi.domain.spectrum import ReferenceSpectrum

MODES = ("positive", "negative")


@dataclass
class LibraryIndex:
    """Mass-sorted reference spectra with their cleaned peaks.

    Attributes:
        smiles: SMILES per structure (the first seen for its metric key).
        keys: Metric key per structure.
        structure_mass: Neutral monoisotopic mass per structure (Da).
        libraries: Library names; ``spec_library`` indexes into it.
        adducts: Adduct names; ``spec_adduct`` indexes into it.
        spec_structure: Structure index per spectrum.
        spec_mass: Structure mass per spectrum (sorted within each mode).
        spec_library: Library code per spectrum.
        spec_adduct: Adduct code per spectrum.
        mode_bounds: ``{mode: (start, stop)}`` spectrum ranges.
        peak_offsets: Spectrum ``i`` owns peaks ``peak_offsets[i]:peak_offsets[i + 1]``.
        peak_mz: Cleaned peak m/z, sorted within each spectrum.
        peak_intensity: Cleaned, L2-normalised intensities.
        cleaning: Cleaning settings used to build the index (queries must use the same).
    """

    smiles: list[str]
    keys: list[str]
    structure_mass: np.ndarray
    libraries: list[str]
    adducts: list[str]
    spec_structure: np.ndarray
    spec_mass: np.ndarray
    spec_library: np.ndarray
    spec_adduct: np.ndarray
    mode_bounds: dict[str, tuple[int, int]]
    peak_offsets: np.ndarray
    peak_mz: np.ndarray
    peak_intensity: np.ndarray
    cleaning: CleaningConfig

    @property
    def n_spectra(self) -> int:
        """Number of indexed spectra."""
        return int(self.spec_structure.size)

    @classmethod
    def build(cls, references: Iterable[ReferenceSpectrum], cleaning: CleaningConfig | None = None) -> LibraryIndex:
        """Clean and index references; spectra without a structure mass, a known mode or peaks are skipped."""
        cleaning = cleaning or CleaningConfig()
        structure_of: dict[str, int] = {}
        smiles: list[str] = []
        keys: list[str] = []
        masses: list[float] = []
        lib_code: dict[str, int] = {}
        adduct_code: dict[str, int] = {}
        rows: list[tuple[int, int, int, int]] = []  # mode, structure, library, adduct
        mz_parts: list[np.ndarray] = []
        int_parts: list[np.ndarray] = []
        for ref in references:
            s = ref.spectrum
            mass = ref.structure.monoisotopic_mass
            if mass is None or s.ionization_mode not in MODES:
                continue
            mz, inten = clean_peaks(s.mz, s.intensity, s.precursor_mz, cleaning)
            if mz.size == 0:
                continue
            key = ref.structure.ik14
            sid = structure_of.get(key)
            if sid is None:
                sid = structure_of[key] = len(keys)
                keys.append(key)
                smiles.append(ref.structure.smiles)
                masses.append(mass)
            lib = lib_code.setdefault(ref.library, len(lib_code))
            add = adduct_code.setdefault(s.adduct, len(adduct_code))
            rows.append((MODES.index(s.ionization_mode), sid, lib, add))
            mz_parts.append(mz.astype(np.float32))
            int_parts.append(inten.astype(np.float32))
        structure_mass = np.asarray(masses, dtype=np.float64)
        table = np.asarray(rows, dtype=np.int64).reshape(-1, 4)
        spec_mass = structure_mass[table[:, 1]] if len(rows) else np.empty(0)
        order = np.lexsort((spec_mass, table[:, 0]))
        lengths = np.fromiter((mz_parts[i].size for i in order), dtype=np.int64, count=order.size)
        offsets = np.zeros(order.size + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        peak_mz = np.concatenate([mz_parts[i] for i in order]) if order.size else np.empty(0, np.float32)
        del mz_parts[:]  # free as early as possible: two copies of the peaks are the build peak
        peak_int = np.concatenate([int_parts[i] for i in order]) if order.size else np.empty(0, np.float32)
        modes = table[order, 0]
        bounds = {
            m: (int(np.searchsorted(modes, i)), int(np.searchsorted(modes, i, "right"))) for i, m in enumerate(MODES)
        }
        return cls(
            smiles=smiles,
            keys=keys,
            structure_mass=structure_mass,
            libraries=list(lib_code),
            adducts=list(adduct_code),
            spec_structure=table[order, 1].astype(np.int32),
            spec_mass=spec_mass[order],
            spec_library=table[order, 2].astype(np.int16),
            spec_adduct=table[order, 3].astype(np.int16),
            mode_bounds=bounds,
            peak_offsets=offsets,
            peak_mz=peak_mz,
            peak_intensity=peak_int,
            cleaning=cleaning,
        )

    def save(self, directory: str | Path) -> None:
        """Write ``arrays.npz``, ``structures.parquet`` and ``meta.json`` into ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(
            directory / "arrays.npz",
            structure_mass=self.structure_mass,
            spec_structure=self.spec_structure,
            spec_mass=self.spec_mass,
            spec_library=self.spec_library,
            spec_adduct=self.spec_adduct,
            peak_offsets=self.peak_offsets,
            peak_mz=self.peak_mz,
            peak_intensity=self.peak_intensity,
        )
        pl.DataFrame({"smiles": self.smiles, "key": self.keys}).write_parquet(directory / "structures.parquet")
        meta = {
            "libraries": self.libraries,
            "adducts": self.adducts,
            "mode_bounds": self.mode_bounds,
            "cleaning": asdict(self.cleaning),
        }
        (directory / "meta.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, directory: str | Path) -> LibraryIndex:
        """Read an index written by ``save``."""
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())
        structures = pl.read_parquet(directory / "structures.parquet")
        with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
            data = {name: arrays[name] for name in arrays.files}
        return cls(
            smiles=structures["smiles"].to_list(),
            keys=structures["key"].to_list(),
            libraries=meta["libraries"],
            adducts=meta["adducts"],
            mode_bounds={m: tuple(b) for m, b in meta["mode_bounds"].items()},
            cleaning=CleaningConfig(**meta["cleaning"]),
            **data,
        )

    def window(self, mode: str, mass: float, ppm: float) -> tuple[int, int]:
        """Spectrum range whose structure mass is within ``ppm`` of ``mass`` in ``mode``."""
        if mode not in self.mode_bounds:
            return 0, 0
        start, stop = self.mode_bounds[mode]
        tol = mass * ppm * 1e-6
        masses = self.spec_mass[start:stop]
        return start + int(np.searchsorted(masses, mass - tol)), start + int(
            np.searchsorted(masses, mass + tol, "right")
        )

    def peaks_of(self, spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Concatenated peaks of ``spectra`` and, per peak, the position of its spectrum in ``spectra``."""
        starts = self.peak_offsets[spectra]
        lengths = self.peak_offsets[spectra + 1] - starts
        owner = np.repeat(np.arange(spectra.size), lengths)
        first = np.zeros(spectra.size, dtype=np.int64)
        np.cumsum(lengths[:-1], out=first[1:])
        positions = starts[owner] + np.arange(owner.size) - first[owner]
        return self.peak_mz[positions], self.peak_intensity[positions], owner

    def mask_excluding(self, libraries: Sequence[str], folds: Sequence[int]) -> np.ndarray:
        """Allowed-spectrum mask hiding ``libraries``' spectra of structures in ``folds``.

        This hides the query spectra of a held-out fold while keeping other libraries' spectra of the
        same structures, as for a class-1 test molecule.
        """
        codes = [self.libraries.index(lib) for lib in libraries if lib in self.libraries]
        in_folds = self._in_folds(folds)
        hidden = np.isin(self.spec_library, codes) & in_folds[self.spec_structure]
        return ~hidden

    def mask_excluding_structures(self, folds: Sequence[int]) -> np.ndarray:
        """Allowed-spectrum mask hiding every spectrum of structures in ``folds`` (structure-disjoint)."""
        in_folds = self._in_folds(folds)
        return ~in_folds[self.spec_structure]

    def _in_folds(self, folds: Sequence[int]) -> np.ndarray:
        wanted = set(folds)
        return np.fromiter((fold_of(k) in wanted for k in self.keys), dtype=bool, count=len(self.keys))

    def structures_with_spectra(self, allowed: np.ndarray | None = None) -> set[str]:
        """Metric keys that keep at least one allowed spectrum."""
        ids = self.spec_structure if allowed is None else self.spec_structure[allowed]
        return {self.keys[i] for i in np.unique(ids)}
