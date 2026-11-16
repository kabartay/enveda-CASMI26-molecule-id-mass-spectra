# Enveda CASMI 2026: molecule identification from mass spectra

Personal entry to the Kaggle competition
[enveda-CASMI26-molecule-id-mass-spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

For each of ~400 test molecules (~1,500 Bruker timsTOF MS/MS spectra) submit up to 25 ranked
SMILES. Score: MRR@25, a guess is correct when its stereo-stripped, tautomer-canonical
InChIKey14 matches the answer (RDKit 2026.03.3).

## Status

| Piece | State |
|---|---|
| Metric replica, folds on the metric key, adoption rule | done |
| Library search (class 1: structures with public spectra) | implemented, being evaluated (`openspec/changes/add-library-search-baseline`) |
| PubChem/COCONUT retrieval (class 2) | planned |
| Learned re-ranker | planned |

Results and every decision are in [docs/DESIGN.md](docs/DESIGN.md).

## How it works

1. `build-key-cache`: the metric's key, formula and mass for every training SMILES (the shipped
   `inchikey14` is not tautomer-canonical for 1.6% of them).
2. `build-library-index`: every usable training spectrum cleaned once and sorted by structure mass.
3. `predict`: for each test spectrum, the neutral mass from precursor and adduct selects library
   spectra in a ppm window; cosine of cleaned peaks scores them; scores are aggregated per structure
   over the molecule's spectra; the best 25 distinct keys are submitted.
4. `evaluate`: the same pipeline on held-out timsTOF structures, with the query library's spectra of
   the held-out fold hidden (`class1`) or the fold's structures hidden entirely (`disjoint`).

## Layout

| Path | Contents |
|---|---|
| `casmi/domain/` | Entities and pure rules: spectra, adducts, peak cleaning and cosine, candidates, MRR, folds |
| `casmi/application/` | Ports (Protocols) and use cases: identify molecules, held-out sets, evaluation, adoption rule |
| `casmi/adapters/` | RDKit metric key, structure cache, parquet readers, library index and search, submission CSV |
| `casmi/interfaces/` | CLI (`python -m casmi`), the composition root |
| `tests/` | pytest; `test_architecture.py` enforces the layer rule; `data` tests skip without the files |
| `openspec/` | Specs (current behaviour) and changes (planned, in progress, archived) |
| `docs/` | [ARCHITECTURE](docs/ARCHITECTURE.md), [COMPETITION](docs/COMPETITION.md), [DATA](docs/DATA.md), [DESIGN](docs/DESIGN.md) (decision log), [SUBMISSION](docs/SUBMISSION.md) |
| `notebooks/submit/` | Kaggle script kernel that builds the caches and predicts offline |
| `scripts/experiments/` | One-off analyses; `scripts/kaggle/` stages the notebook's private inputs |
| `data/`, `runs/`, `refs/`, `build/` | Competition files, caches, run outputs, staging (not in git) |

## Setup

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -e .
kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data/raw
(cd data/raw && unzip -o *.zip && rm *.zip)
.venv/bin/python -m casmi build-key-cache --workers 6   # ~11 min, data/cache/structure_keys.parquet
.venv/bin/python -m casmi build-library-index           # data/cache/library_index/
.venv/bin/python -m pytest
```

## Commands

```bash
.venv/bin/python -m casmi evaluate --fold 0 --protocol class1 --name lib-f0   # held-out MRR, saves runs/lib-f0.json
.venv/bin/python -m casmi compare runs/a.json runs/b.json                     # adoption rule
.venv/bin/python -m casmi predict --out submissions/submission.csv
.venv/bin/python -m casmi check-submission submissions/submission.csv
.venv/bin/python -m casmi holdout-stats --fold 0 --library enveda-np-examples
```

Submitting on Kaggle: [docs/SUBMISSION.md](docs/SUBMISSION.md).

## Licences

The code in this repository is released under the [MIT licence](LICENSE), the licence the competition
requires of winning code.

Dependencies: RDKit (BSD-3-Clause), numpy (BSD-3-Clause), pyarrow (Apache-2.0), polars (MIT),
scikit-learn (BSD-3-Clause), LightGBM (MIT).

The competition data is CC BY-NC 4.0 and may not be redistributed. It is not in this repository, and
nothing derived from it (caches, indexes, run outputs) is committed or uploaded publicly; the Kaggle
notebook rebuilds its caches from the mounted competition data.

The repository stays private, with no collaborators, until the competition ends (2026-12-14): the
competition rules forbid sharing code privately outside a team.
