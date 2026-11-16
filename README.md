# Enveda CASMI 2026: molecule identification from mass spectra

Personal entry to the Kaggle competition
[enveda-CASMI26-molecule-id-mass-spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

For each of ~400 test molecules (~1,500 Bruker timsTOF MS/MS spectra) submit up to 25 ranked
SMILES. Score: MRR@25, a guess is correct when its stereo-stripped, tautomer-canonical
InChIKey14 matches the answer (RDKit 2026.03.3).

## Layout

| Path | Contents |
|---|---|
| `casmi/domain/` | Entities and pure rules: spectra, adducts, peak cleaning and cosine, candidates, MRR, folds |
| `casmi/application/` | Ports (Protocols) and use cases: identify molecules, build held-out sets, evaluate, adoption rule |
| `casmi/adapters/` | RDKit metric key, parquet readers, submission CSV |
| `casmi/interfaces/` | CLI (`python -m casmi`), the composition root |
| `tests/` | pytest; `test_architecture.py` enforces the layer rule; `data` tests skip without the files |
| `openspec/` | Specs (current behaviour) and changes (planned, in progress, archived) |
| `docs/` | [ARCHITECTURE](docs/ARCHITECTURE.md), [COMPETITION](docs/COMPETITION.md), [DATA](docs/DATA.md), [DESIGN](docs/DESIGN.md) (decision log) |
| `scripts/experiments/` | One-off analyses |
| `data/raw/`, `refs/` | Competition files and pages (not in git) |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -e .
kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data/raw
(cd data/raw && unzip -o *.zip && rm *.zip)
.venv/bin/python -m casmi build-key-cache --workers 6   # ~11 min, data/cache/structure_keys.parquet
.venv/bin/python -m pytest
```

## Commands

```bash
.venv/bin/python -m casmi predict --out submissions/submission.csv
.venv/bin/python -m casmi check-submission submissions/submission.csv
.venv/bin/python -m casmi holdout-stats --fold 0 --library enveda-np-examples
```

## Licences

Code dependencies: RDKit (BSD-3-Clause), numpy (BSD-3-Clause), pyarrow (Apache-2.0), polars (MIT),
scikit-learn (BSD-3-Clause), LightGBM (MIT). The competition data is CC BY-NC 4.0 and may not be
redistributed; it stays out of this repository. Winning code must be released under MIT.
