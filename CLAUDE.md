# Working rules for this repository

Personal Kaggle entry (not Finkele work). Repository and chat are in English.

## Competition facts (from refs/pages/, fetched 2026-11-16)

- Final submission deadline 2026-12-14 23:59 UTC; entry and team-merger deadline 2026-12-07. Rules accepted.
- 5 submissions per day, 2 final picks. Ask the owner before every Kaggle submission unless told to submit freely.
- Code competition: notebook, CPU or GPU, at most 9 h, internet off, output `submission.csv`.
  RDKit is not in the Kaggle image: ship the wheel (rdkit 2026.3.3) as a dataset input.
- The visible `test.parquet` (1,213 spectra, 400 molecules) is copied from train; the hidden set replaces it at scoring.
- External data must be free and public (PubChem, COCONUT, pre-trained models allowed). Winners release code under MIT.
- Competition data is CC BY-NC 4.0: never commit it, upload it anywhere public, or put it in a public Kaggle dataset.
- Metric: `casmi/metric.py` mirrors the official notebook (stereo stripped, then tautomer canonicalised, InChIKey14). Keep `tests/test_metric.py` passing.

## Machine

- The Mac is shared with a 24/7 pipeline (~3 cores). Check `memory_pressure` before heavy jobs.
- Never load `train.parquet` whole into pandas. Read only needed columns with polars/pyarrow, or row group by row group (21 groups).
- Kaggle GPU quota belongs to fintfm: do not use it here unless the owner says so.

## Process

- Run tools with `.venv/bin/python` (Python 3.12).
- Validation folds are structure-disjoint (grouped by `inchikey14`). Adopt a change only when the paired bootstrap
  95% CI of the MRR gain is above zero and every fold improves; record the rule's outcome either way.
- Document every finding, failure and idea in `docs/DESIGN.md`; analysis scripts go in `scripts/experiments/`.
- Public notebooks are read as text for ideas only; never submit or build on one without checking it.
- Commits use the personal gmail address and carry no Claude or AI attribution lines.
