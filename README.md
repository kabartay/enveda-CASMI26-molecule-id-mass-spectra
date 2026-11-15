# Enveda CASMI 2026: molecule identification from mass spectra

Personal entry to the Kaggle competition
[enveda-CASMI26-molecule-id-mass-spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

For each of ~400 test molecules (~1,500 Bruker timsTOF MS/MS spectra) submit up to 25 ranked
SMILES. Score: MRR@25, a guess is correct when its stereo-stripped, tautomer-canonical
InChIKey14 matches the answer (RDKit 2026.03.3).

## Layout

| Path | Contents |
|---|---|
| `casmi/` | Library code. `metric.py` reproduces the official scorer. |
| `scripts/` | Entry points; `scripts/experiments/` holds one-off analyses. |
| `tests/` | pytest, no competition data needed. |
| `docs/DESIGN.md` | Decision log, results, ideas not yet tried. |
| `data/raw/` | Competition files (not in git). |
| `refs/` | Competition pages and metric notebook (not in git). |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data/raw
(cd data/raw && unzip -o *.zip && rm *.zip)
.venv/bin/python -m pytest
```

## Data licence

The competition data is CC BY-NC 4.0 and may not be redistributed; it stays out of this
repository. Winning code must be released under MIT.
