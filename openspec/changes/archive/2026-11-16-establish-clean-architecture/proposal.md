## Why

The repository had one flat module (`casmi/metric.py`). The pipeline will combine library search,
database retrieval and a learned re-ranker, each tried in several variants over four weeks, and it must
run unchanged both locally and in an offline Kaggle notebook. Separating pure rules from I/O and from
wiring lets each variant be swapped behind a port and tested without the 3 GB data file.

## What Changes

- Package `casmi` split into four layers: `domain` (entities, adduct arithmetic, peak cleaning and
  cosine, candidate dedupe, MRR, paired bootstrap, folds), `application` (ports and the use cases
  IdentifyMolecules, build_holdout, evaluate, adoption_rule), `adapters` (RDKit keyer, parquet
  sources, CSV submission), `interfaces` (CLI `python -m casmi`).
- The metric replica moves to `adapters/rdkit_structures.py` (key) and `domain/scoring.py` (rule).
- `tests/test_architecture.py` fails if a layer imports an outer one or if `domain`/`application`
  import anything beyond the standard library and numpy.
- pyproject.toml carries ruff and pytest settings; tests marked `data` skip without the data.

## Non-goals

- No candidate generator yet: `predict` writes a valid fallback-only submission. The first generator is
  the change `add-library-search-baseline`.
- No Kaggle notebook yet.

## Falsified by

Not a modelling change; it is rejected if the suite (`.venv/bin/python -m pytest`) fails or the CLI
cannot write a submission that `check-submission` accepts.

## Cost

Under 1 CPU hour. Streaming all of train.parquet for one library peaks at 4.8 GB RSS (MEASURED,
`/usr/bin/time -l python -m casmi holdout-stats --library enveda-np-examples`).

## Capabilities

### New Capabilities
- `architecture`: layer rule, ports, composition root.
- `scoring`: the competition metric replica and the adoption rule.
- `data-access`: reading queries and reference spectra lean.
- `submission`: writing and validating `submission.csv`.
- `validation`: structure-disjoint held-out folds.

### Modified Capabilities
None.

## Impact

`casmi/` rewritten into layers; `casmi/metric.py` and `pytest.ini` removed; `scripts/inspect_data.py`
moved to `scripts/experiments/`. Dependencies unchanged (rdkit BSD-3, numpy BSD-3, pyarrow Apache-2.0,
polars MIT, scikit-learn BSD-3, lightgbm MIT), all compatible with the MIT release winners owe.
