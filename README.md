# Enveda CASMI 2026: molecule identification from mass spectra

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![RDKit 2026.3.3](https://img.shields.io/badge/RDKit-2026.3.3-blue.svg)

A personal entry to the Kaggle competition
[Enveda CASMI 2026: Molecule ID from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

Given the tandem mass spectra (MS/MS) of an unknown molecule, propose up to 25 chemical structures,
best guess first. The hidden test set has ~400 molecules and ~1,500 spectra, all from a Bruker timsTOF.
The score is the mean reciprocal rank of the first correct guess (MRR@25). A guess is correct when its
InChIKey first block matches the answer after removing stereochemistry and canonicalising the tautomer
with RDKit 2026.03.3.

## Contents

- [Approach](#approach)
- [Status and results](#status-and-results)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Validation](#validation)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Licences and data](#licences-and-data)

## Approach

Each test molecule belongs to one of three hidden classes, and each class needs a different tool:

| Class | What is known | How this entry finds it |
|---|---|---|
| 1. In public spectral libraries | reference spectra of the structure exist | library search against the 2.5 M training spectra |
| 2. Known structure, no public spectra | the structure is in PubChem or COCONUT | retrieval by formula and mass, then ranking (planned) |
| 3. Novel structure | not in PubChem | de novo generation (mostly out of scope) |

The pipeline for a molecule:

```
spectra of one molecule
  │  precursor m/z + adduct  ──►  neutral mass
  ▼
candidate generators (library search; database retrieval later)
  │  candidates keyed by the metric's InChIKey14, so tautomers never take two slots
  ▼
optional learned re-ranker (later)
  ▼
best 25 distinct structures  ──►  submission.csv
```

Library search, in more detail:

1. Every training spectrum is cleaned once (1% intensity floor, nothing above precursor + 2 Da, top 128
   peaks, square-root intensities) and indexed by the neutral mass of its labelled structure.
2. For each query spectrum, the neutral mass implied by its precursor and adduct selects the references
   within a ppm window. Each reference is scored by the cosine of matched peaks (0.01 Da tolerance).
3. Scores are aggregated per structure over all of the molecule's spectra.
4. Structures in the mass window with no matching spectrum are still listed below every match, most
   frequently measured first.

## Status and results

| Step | State |
|---|---|
| Local copy of the metric, structure-disjoint folds on the metric key, adoption rule | done |
| Library search (class 1) | held-out MRR 0.900, recall@25 0.992 (250 `enveda-np-examples` molecules, 5 folds, `class1` protocol) |
| First leaderboard submission | public LB 0.142 (library search only; 38 min on Kaggle CPU) |
| Second leaderboard submission | public LB 0.219 (COCONUT + PubChemLite candidates, analogues, fragments, MassBank, LightGBM ranker; 95 min on Kaggle CPU) |
| Third leaderboard submission | public LB 0.289 (same, ranker without the popularity and annotation features; 98 min on Kaggle CPU) |
| Fourth leaderboard submission | public LB 0.290 (same, plus the fingerprint model's score as a ranker input; 89 min on Kaggle CPU) |
| Fifth leaderboard submission | public LB 0.272 (no prior at all: ranker and candidate pool without popularity, annotation, COCONUT and NP-likeness; 90 min on Kaggle CPU) |
| Sixth leaderboard submission | public LB 0.245 (as the fifth, with COCONUT membership and NP-likeness back in the ranker; 93 min on Kaggle CPU) |
| Public-notebook forks (2026-12-06 to 14) | jnliang 0.526, sanpier 0.531, cosmorin c532 0.532; c532 plus published-example exclusion (c532 npx) 0.535 |
| **Final (closed 2026-12-14)** | **private rank 922; picks c532 npx (private 0.372, our best) and c532 fork (private 0.370); best own pipeline private 0.267** |

The held-out figure covers class 1 only: every `np-examples` structure has spectra in other libraries.
The overall test score depends on the hidden class mix. All results, including rejected variants, are in
[docs/DESIGN.md](docs/DESIGN.md).

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), the [Kaggle CLI](https://github.com/Kaggle/kaggle-api)
with the competition rules accepted, ~10 GB free disk, and 8 GB free RAM (the index build peaks at a
6.2 GB memory footprint, streaming the training file at about 5 GB).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -e .

kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data/raw
(cd data/raw && unzip -o *.zip && rm *.zip)

.venv/bin/python -m casmi build-key-cache --workers 6   # ~11 min with 6 workers
.venv/bin/python -m casmi build-library-index           # ~17 min, 464 MB on disk
.venv/bin/python -m pytest                              # tests marked `data` skip without data/raw
```

Both caches go to `data/cache/` (set `CASMI_CACHE` to move them); `CASMI_DATA` points at the
competition files (default `data/raw`).

## Commands

All commands run as `.venv/bin/python -m casmi <command>`.

| Command | Does |
|---|---|
| `build-key-cache [--workers N]` | Metric key, formula and mass of every training SMILES |
| `build-library-index` | Clean and index every usable training spectrum |
| `evaluate --fold F [--protocol class1\|disjoint] [--ppm P] [--aggregation max\|top3\|spectrum_mean] [--name N]` | Held-out MRR and recall@25; `--name` saves per-molecule scores to `runs/N.json` |
| `compare runs/a.json runs/b.json` | Paired bootstrap of two saved runs and the adoption decision |
| `predict [--out PATH]` | Write a submission for `test.parquet` |
| `check-submission PATH` | Validate a submission with Kaggle's rejection rules |
| `holdout-stats --fold F [--library L]` | Size of a held-out fold |

Submitting on Kaggle is described in [docs/SUBMISSION.md](docs/SUBMISSION.md).

## Validation

- **Folds.** Every structure falls in one of 5 folds by a salted hash of the metric's key, so a
  structure's spectra from every library, and every tautomer the metric treats as one answer, share a
  fold. The shipped `inchikey14` column is not tautomer-canonical for 1.6% of training SMILES, so it is
  never used for folds or matching.
- **Queries.** Held-out queries come from the two timsTOF libraries (`enveda-np-examples`, which uses the
  test's pipeline, and `enveda-180`) and keep only test-like spectra: the ten test adducts, a raw base
  peak of at least 1,000 counts, and a precursor within 20 ppm of the label.
- **Protocols.** `class1` hides only the query library's spectra of the held-out fold, so other
  libraries' spectra of the same structure stay searchable, as for a class-1 test molecule. `disjoint`
  hides every spectrum of the fold's structures, as for classes 2 and 3.
- **Adoption rule.** A change is adopted only when the paired bootstrap 95% interval of the MRR gain is
  above zero and every fold gains. The public leaderboard is used as a check, not for selection.

## Repository layout

The code follows a clean architecture: dependencies point inwards only, and `tests/test_architecture.py`
enforces it.

```
casmi/
  domain/        entities and pure rules: spectra, adducts, peak cleaning and cosine, candidates, MRR, folds
  application/   ports (typing.Protocol) and use cases: identify molecules, held-out sets, evaluation
  adapters/      RDKit metric key, structure cache, parquet readers, library index and search, submission CSV
  interfaces/    command-line interface, the only place adapters are wired together
tests/           pytest, mirroring the package
openspec/        specifications (current behaviour) and changes (planned, open, archived)
docs/            architecture, competition rules, data facts, decision log, submission guide
notebooks/submit Kaggle script kernel: builds the caches offline and predicts
scripts/         one-off analyses (experiments/) and Kaggle staging (kaggle/)
```

`data/`, `runs/`, `refs/` and `build/` hold competition files, caches, run outputs and staging; none
of them is in git.

## Documentation

| Document | Contents |
|---|---|
| [docs/COMPETITION.md](docs/COMPETITION.md) | Rules, metric, submission format, timeline, licences |
| [docs/DATA.md](docs/DATA.md) | Measured facts about the training and test files, the two keys, memory |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, ports, where new code goes, known costs |
| [docs/DESIGN.md](docs/DESIGN.md) | Decision log: every decision, result, finding and untried idea |
| [docs/SUBMISSION.md](docs/SUBMISSION.md) | Kaggle notebook inputs and submission steps |
| [openspec/README.md](openspec/README.md) | How work is proposed, specified, verified and archived |

## Licences and data

The code is released under the [MIT licence](LICENSE), the licence the competition requires of winning
code.

| Dependency | Licence |
|---|---|
| RDKit | BSD-3-Clause |
| numpy | BSD-3-Clause |
| scipy | BSD-3-Clause |
| pyarrow | Apache-2.0 |
| polars | MIT |
| scikit-learn | BSD-3-Clause |
| LightGBM | MIT |

The competition data is licensed CC BY-NC 4.0 by the organisers and may not be redistributed. It is not
in this repository, and nothing derived from it (caches, indexes, run outputs) is committed or uploaded
publicly; the Kaggle notebook rebuilds its caches from the mounted competition data. To reproduce, accept
the competition rules on Kaggle and download the data yourself.

The competition ended on 2026-12-14 and the repository was made public on 2026-12-15, after a check that
nothing derived from the competition data is tracked. Third-party notebook code was never committed.

## Acknowledgements

The competition and its data are provided by Enveda on Kaggle. The name revives the
[Critical Assessment of Small Molecule Identification (CASMI)](https://pubmed.ncbi.nlm.nih.gov/24958137/),
founded in 2012 by Emma Schymanski and Steffen Neumann. The training set aggregates public spectral
libraries (GNPS, MassBank, MoNA, RIKEN, MS-DIAL, MSnLib and others); see the competition's data page for
sources and their terms.
