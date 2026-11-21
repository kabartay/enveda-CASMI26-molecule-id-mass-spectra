## Why

The owner wants a public Kaggle notebook (2026-11-21): our findings plus a compact, runnable pipeline. Almost every
public notebook above 0.46 runs one shared pipeline on one CC BY-NC-SA asset collection; ours is independent, built
from primary sources with clean licences, and we have LB measurements nobody has posted (offline check vs LB on
prior features, the tie-order leak, the fingerprint epochs and width study). Owner's terms: code public (MIT), clean
external caches public, models derived from competition data trained inside the run, never uploaded.

## What Changes

- A torch trainer for the A5 fingerprint MLP that writes the same `.npz` format as the numpy one, so scoring is
  unchanged; it runs on CUDA (Kaggle T4), MPS (local M3 Max) or CPU. The numpy trainer stays the reference.
- `notebooks/public/`: one notebook that builds the caches, trains fold and full fingerprint models on the GPU,
  writes the class1 and disjoint dumps, trains the ranker, predicts and validates, with the findings written up
  between the steps (measured numbers only, each with its source in docs/DESIGN.md).
- Two public datasets: `casmi-public-code` (the `casmi` package, MIT) and `casmi-public-extra` (COCONUT cache
  CC0, slim PubChemLite CC BY 4.0 with attribution, MassBank index of CC0 / CC BY / CC BY-SA records, published
  under CC BY-SA 4.0). Nothing derived from competition data in either.

## Non-goals

The shared asset collection; forward simulators; beating 0.495 with this notebook.

## Falsified by

If the torch trainer's fingerprint-only MRR differs from the numpy trainer's by more than 0.02 on the same folds,
or the in-run pipeline does not fit in 9 h on a Kaggle T4, the notebook is not published as runnable.

## Cost

Local development on the M3 Max (MPS). Kaggle GPU (owner's 30 h a week, used sparingly): about 1-2 runs of up to
9 h. Owner approval before making anything public and before each submission.
