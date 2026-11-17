"""Systematic precursor mass error of the timsTOF libraries (same instrument as the test).

For test-like spectra (test adducts, base peak >= 1000) of enveda-np-examples and enveda-180: the signed
ppm error between the measured precursor and the labelled structure's ion, overall and per adduct, and
the window half-width that keeps 95% / 99% of spectra around zero and around the median.

Usage: .venv/bin/python scripts/experiments/mass_offset.py
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.interfaces.cli import MAX_ABS_PPM, MIN_BASE_PEAK, data_dir, load_structures


def main() -> None:
    """Print the signed ppm error distribution per library and adduct."""
    structures = load_structures()
    for lib in ("enveda-np-examples", "enveda-180"):
        source = ParquetReferenceSource(data_dir() / "train.parquet", max_abs_ppm=MAX_ABS_PPM, structures=structures)
        errors: dict[str, list[float]] = defaultdict(list)
        for ref in source.references(libraries=[lib]):
            s = ref.spectrum
            if s.adduct not in TEST_ADDUCTS or ref.precursor_error_ppm is None:
                continue
            if s.base_peak_intensity is not None and s.base_peak_intensity < MIN_BASE_PEAK:
                continue
            errors[s.adduct].append(ref.precursor_error_ppm)
        every = np.concatenate([np.array(v) for v in errors.values()])
        median = float(np.median(every))
        print(f"{lib}: {every.size} spectra, signed ppm error median {median:+.2f}, mean {every.mean():+.2f}")
        for q in (95, 99):
            print(
                f"  {q}% within +/-{np.percentile(np.abs(every), q):.1f} ppm of 0, "
                f"+/-{np.percentile(np.abs(every - median), q):.1f} ppm of the median"
            )
        for adduct, values in sorted(errors.items(), key=lambda kv: -len(kv[1])):
            v = np.array(values)
            p5, p50, p95 = np.percentile(v, [5, 50, 95])
            print(f"  {adduct:<16} n={v.size:>7}  p5 {p5:+.2f}  median {p50:+.2f}  p95 {p95:+.2f}")


if __name__ == "__main__":
    main()
