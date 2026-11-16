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
- CLI `evaluate --fold F --protocol class1|disjoint` reporting MRR, recall@25, MRR split by whether the
  structure keeps library spectra, timing and peak RSS; `--name` saves per-molecule scores to `runs/`, and
  `compare` applies the adoption rule to two saved runs.
- Validation protocol (found while implementing): with structure-disjoint folds the answer is never in
  the library, so library search scores 0 by construction. A class-1 test molecule is a new timsTOF
  measurement of a structure with public spectra, so the `class1` protocol hides only the query
  library's spectra of the held-out fold and keeps other libraries' spectra of the same structures.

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
- `validation`: held-out queries keep only test-like spectra; two evaluation protocols.

## Impact

New `casmi/adapters/library_search.py`; CLI `evaluate`; Kaggle notebook for the first LB submission
(owner approves each upload).
