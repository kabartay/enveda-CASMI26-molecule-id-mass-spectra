## 1. Layers

- [x] 1.1 Domain: spectrum, adducts, peaks, candidates, scoring, folds. Verify: `pytest tests/domain` (passed)
- [x] 1.2 Application: ports, IdentifyMolecules, build_holdout, evaluate, adoption_rule. Verify: `pytest tests/application` (passed)
- [x] 1.3 Adapters: RDKit keyer, parquet query/reference sources, CSV submission. Verify: `pytest tests/adapters` (passed, data tests included)
- [x] 1.4 Interfaces: `python -m casmi predict | check-submission | holdout-stats`. Verify: `predict --out submissions/smoke.csv` then `check-submission` -> "OK: 400 molecules"
- [x] 1.5 Layer rule test. Verify: `pytest tests/test_architecture.py` (passed)

## 2. Checks on real data

- [x] 2.1 Visible test file reads as 400 queries, 1,213 spectra, only test adducts (MEASURED, test_parquet_spectra)
- [x] 2.2 Adduct arithmetic: median |ppm| < 10 on 300 enveda-np-examples rows (MEASURED, test_parquet_spectra)
- [x] 2.3 Metric key vs shipped `inchikey14`: 1,892 / 2,000 structures agree (MEASURED, 94.6%); follow-up change `fold-on-metric-key`
- [x] 2.4 Fold 0 of enveda-np-examples: 50 structures, 245 spectra; 4.8 GB peak RSS (MEASURED, `holdout-stats`)

## 3. Docs

- [x] 3.1 docs/ARCHITECTURE.md, docs/DATA.md, docs/COMPETITION.md written; docs/DESIGN.md decision row added
- [x] 3.2 `.venv/bin/ruff check casmi tests scripts` clean
