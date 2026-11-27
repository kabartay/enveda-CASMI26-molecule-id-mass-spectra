## Why

The owner wants a public Kaggle notebook (2026-11-21): our findings plus a compact, runnable pipeline. Almost every
public notebook above 0.46 runs one shared pipeline on one CC BY-NC-SA asset collection; ours is independent, built
from primary sources with clean licences, and we have LB measurements nobody has posted (offline check vs LB on
prior features, the tie-order leak, the fingerprint epochs and width study). Owner's terms: code public (MIT), clean
external caches public; models trained locally on the M3 Max GPU and published as a public CC BY-NC 4.0 dataset
(owner, 2026-11-21, changed from "trained in-run" to spare the Kaggle GPU quota); the notebook runs on Kaggle CPU.

## What Changes

- A torch trainer for the A5 fingerprint MLP that writes the same `.npz` format as the numpy one, so scoring is
  unchanged; it runs on MPS (local M3 Max), CUDA or CPU. The numpy trainer stays the reference.
- `notebooks/public/`: one CPU notebook that builds the caches from the competition data, predicts with the
  published models and validates, with the findings written up between the steps (measured numbers only, each with
  its source in docs/DESIGN.md).
- Two public datasets: `casmi-public-code` (the `casmi` package, MIT) and `casmi-public-extra` (COCONUT cache
  CC0, slim PubChemLite CC BY 4.0 with attribution, MassBank index of CC0 / CC BY / CC BY-SA records, published
  under CC BY-SA 4.0), plus `casmi-public-models` (the ranker and fingerprint model the notebook uses, trained on
  the competition data, CC BY-NC 4.0 with attribution). No raw competition data and no cache built from it.

## Non-goals

The shared asset collection; forward simulators; beating 0.495 with this notebook.

## Falsified by

If the torch trainer's fingerprint-only MRR differs from the numpy trainer's by more than 0.02 on the same folds,
or the notebook does not fit in 9 h on Kaggle CPU, the notebook is not published as runnable.

## Cost

Local training on the M3 Max (MPS); Kaggle CPU for the notebook runs (about 95 min each). No Kaggle GPU. Owner
approval before making anything public and before each submission.
