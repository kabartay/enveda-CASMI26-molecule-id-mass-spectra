## Why

Class 1 test molecules (structures with public reference spectra) should be found by matching their
spectra against the training library. That is the first generator, the baseline every later change is
compared against, and the first real leaderboard submission.

## What Changes

- New adapter `LibrarySearchGenerator` (implements `CandidateGenerator`): for each query spectrum,
  take references of the same ionisation mode whose structure's neutral mass is within a ppm window of
  the mass implied by the query's precursor and adduct; score each with the cosine of cleaned peaks;
  aggregate per structure over the query's spectra (start with max; compare sum of top-k).
- Mass-only fallback: when no reference passes the cosine floor, rank structures in the mass window by
  number of reference spectra.
- A reference index built once per run (mass-sorted arrays per ionisation mode), kept within the
  machine's memory budget.
- CLI `evaluate --generator library --fold F` reporting MRR per fold, recall@25 and timing.

## Non-goals

No PubChem/COCONUT retrieval (class 2), no learned re-ranker, no spectrum embeddings yet.

## Falsified by

The baseline is adopted as the first pipeline unless its held-out MRR on enveda-np-examples-style
queries is below the fallback-only pipeline (0.0), which would mean a bug. Its numbers set the bar.

## Cost

ESTIMATED: index build under 30 min and under 12 GB RAM for all 2.5 M spectra; evaluation of one fold
under 1 CPU hour. Measure before running all folds.

## Capabilities

### New Capabilities
- `candidate-generation`: how candidates are proposed from reference spectra.

### Modified Capabilities
None.

## Impact

New `casmi/adapters/library_search.py`; CLI `evaluate`; Kaggle notebook for the first LB submission
(owner approves each upload).
