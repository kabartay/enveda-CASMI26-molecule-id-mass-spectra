"""External spectral libraries (A9): reference spectra published after, or outside, the training data.

Reads a NIST-format MSP export (MassBank releases ship one) and keeps only records whose licence
allows use here: the record licences come from the release's JSON export (``identifier`` and
``license`` per record), and non-commercial licences (CC BY-NC, CC BY-NC-SA) are dropped. Structures
are keyed with the metric key from the record's SMILES, so they join the training data and the pool.
The result is a separate small ``LibraryIndex``, searched by a second library-search generator.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from casmi.adapters.rdkit_structures import formula_and_mass, ik14
from casmi.domain.spectrum import ReferenceSpectrum, Spectrum, Structure

PERMISSIVE = (
    "creativecommons.org/publicdomain/zero/",
    "creativecommons.org/licenses/by/",
    "creativecommons.org/licenses/by-sa/",
)
"""Licence URL prefixes accepted; NC licences are not."""


def allowed_records(json_path: str | Path) -> set[str]:
    """Record identifiers with a permissive licence, from a MassBank JSON export."""
    records = json.loads(Path(json_path).read_text())
    return {
        r["identifier"]
        for r in records
        if any(p in str(r.get("license", "")) for p in PERMISSIVE) and "identifier" in r
    }


def _records(msp_path: str | Path) -> Iterator[dict]:
    """Each MSP record as a dict of its first header values plus ``peaks`` (list of (m/z, intensity))."""
    record: dict = {"peaks": []}
    with open(msp_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                if len(record) > 1:
                    yield record
                record = {"peaks": []}
            elif line[0].isdigit():
                parts = line.split()
                if len(parts) >= 2:
                    record["peaks"].append((float(parts[0]), float(parts[1])))
            elif ":" in line:
                key, value = line.split(":", 1)
                record.setdefault(key.strip(), value.strip())
    if len(record) > 1:
        yield record


def read_msp(msp_path: str | Path, allowed: set[str] | None, library: str) -> list[ReferenceSpectrum]:
    """MS2 records with a known ionisation mode, SMILES that parses, precursor m/z and peaks.

    Args:
        msp_path: NIST-format MSP file.
        allowed: Record identifiers (``DB#``) to keep; ``None`` keeps all.
        library: Library name given to every reference.
    """
    out = []
    for r in _records(msp_path):
        if allowed is not None and r.get("DB#") not in allowed:
            continue
        mode = {"POSITIVE": "positive", "NEGATIVE": "negative"}.get(r.get("Ion_mode", "").upper())
        if r.get("Spectrum_type") != "MS2" or mode is None or not r["peaks"]:
            continue
        try:
            precursor = float(r.get("PrecursorMZ", "nan"))
        except ValueError:
            continue
        smiles = r.get("SMILES", "")
        key = ik14(smiles)
        fm = formula_and_mass(smiles) if key else None
        if key is None or fm is None or not np.isfinite(precursor):
            continue
        peaks = np.array(sorted(r["peaks"]))
        intensity = peaks[:, 1] / peaks[:, 1].max()
        spectrum = Spectrum(r.get("DB#", ""), peaks[:, 0], intensity, precursor, r.get("Precursor_type", ""), mode)
        out.append(ReferenceSpectrum(spectrum, Structure(smiles, key, fm[0], fm[1]), library))
    return out
