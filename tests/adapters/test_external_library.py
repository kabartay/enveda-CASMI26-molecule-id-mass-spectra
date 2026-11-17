"""External MSP library: licence filter, parsing, metric keys."""

from __future__ import annotations

import json
from pathlib import Path

from casmi.adapters.external_library import allowed_records, read_msp
from casmi.adapters.rdkit_structures import ik14

MSP = """Name: Caffeine
DB#: REC-1
SMILES: Cn1cnc2c1c(=O)n(C)c(=O)n2C
Precursor_type: [M+H]+
Spectrum_type: MS2
PrecursorMZ: 195.0877
Ion_mode: POSITIVE
Num Peaks: 2
138.0662 999
110.0713 300

Name: Restricted
DB#: REC-2
SMILES: CCO
Precursor_type: [M+H]+
Spectrum_type: MS2
PrecursorMZ: 47.0491
Ion_mode: POSITIVE
Num Peaks: 1
29.0386 999

Name: MS1 only
DB#: REC-3
SMILES: CCO
Spectrum_type: MS1
PrecursorMZ: 47.0491
Ion_mode: POSITIVE
Num Peaks: 1
47.0491 999
"""
LICENCES = [
    {"identifier": "REC-1", "license": "https://creativecommons.org/licenses/by/4.0/"},
    {"identifier": "REC-2", "license": "https://creativecommons.org/licenses/by-nc/4.0"},
    {"identifier": "REC-3", "license": "https://creativecommons.org/publicdomain/zero/1.0/"},
]


def test_licence_filter_and_parse(tmp_path: Path) -> None:
    (tmp_path / "lib.msp").write_text(MSP)
    (tmp_path / "lib.json").write_text(json.dumps(LICENCES))
    allowed = allowed_records(tmp_path / "lib.json")
    assert allowed == {"REC-1", "REC-3"}  # CC BY-NC dropped
    refs = read_msp(tmp_path / "lib.msp", allowed, "massbank-test")
    assert len(refs) == 1  # REC-3 is MS1
    ref = refs[0]
    assert ref.structure.ik14 == ik14("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
    assert ref.library == "massbank-test"
    assert ref.spectrum.intensity.max() == 1.0 and list(ref.spectrum.mz) == [110.0713, 138.0662]
    assert abs(ref.structure.monoisotopic_mass - 194.0804) < 1e-3


def test_no_licence_filter_keeps_all_ms2(tmp_path: Path) -> None:
    (tmp_path / "lib.msp").write_text(MSP)
    assert len(read_msp(tmp_path / "lib.msp", None, "x")) == 2
