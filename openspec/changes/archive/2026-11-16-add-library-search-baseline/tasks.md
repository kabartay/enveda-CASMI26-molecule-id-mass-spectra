## 1. Generator

- [x] 1.1 Reference index: neutral mass per structure (from formula via the key cache of `fold-on-metric-key`), mass-sorted per mode. Verify: `pytest tests/adapters/test_library_search.py` (hand-built references instead of a tiny parquet; sorting, window, peaks_of, save/load, masks): passed 2026-11-16
- [x] 1.2 `LibrarySearchGenerator` with ppm window, cleaning config, cosine floor, max aggregation (also `top3`, `spectrum_mean`), on the vectorised `cosine_many` (agrees with greedy `cosine` within 0.02 in `tests/domain/test_peaks.py`). Verify: `pytest tests/adapters/test_library_search.py`: passed 2026-11-16
- [x] 1.3 Mass-only fallback. Verify: `test_no_peak_overlap_falls_back_to_most_measured`: passed 2026-11-16

## 2. Evaluation

- [x] 2.0 `python -m casmi build-library-index`; record spectra, peaks, time, peak RSS: 2,406,888 spectra, 272,624 structures, 52.6 M peaks, 1,035 s wall (167 s CPU, machine swapping), peak footprint 6.2 GB, 464 MB on disk
- [x] 2.1 `python -m casmi evaluate --fold 0 --protocol class1` with queries from enveda-np-examples, and from enveda-180; record MRR, recall@25, time, peak RSS: np-examples fold 0, max, 10 ppm: 50 molecules, MRR 0.952, recall@25 1.000, 0.02 s/molecule, 4.0 GB. Best correct reference comes from public libraries only (gnps 15, pluskal_ms2 9, riken 9, mona 8, massbank 6, msdial 3; none from enveda-180), median best cosine correct 0.930 vs wrong 0.646 (`scripts/experiments/class1_match_sources.py`)
- [x] 2.2 Sweep ppm window (5, 10, 20) and aggregation (max, top3, spectrum_mean): run on all 5 folds at once instead of fold 0 only (search is 0.1-0.4 s/molecule; 50 molecules per fold is too few to pick on). 250 molecules, `runs/sweep-2026-11-16.log`: max 0.879 / 0.900 / 0.895 at 5 / 10 / 20 ppm; top3 0.900 / 0.914 / 0.910; spectrum_mean 0.898 / 0.923 / 0.921. Adoption rule against max 10 ppm: spectrum_mean +0.022 (CI +0.002 to +0.044) but fold 1 -0.010: not adopted; top3 +0.014 (CI +0.000 to +0.029), folds 1 and 3 lose: not adopted; 5 and 20 ppm significantly worse. Baseline stays max, 10 ppm
- [x] 2.3 Record class-1 versus class-2 behaviour: np-examples: 249 of 250 structures keep other-library spectra (MRR 0.904 with max 10 ppm), 1 keeps none (MRR 0). enveda-180, 1,000 molecules: 988 keep none (MRR 0, as expected for library search), 12 keep some (MRR 0.79-0.85). enveda-180 is a class-2/3 evaluation set, not a class-1 one

## 3. Submission

- [x] 3.1 Kaggle notebook (offline, rdkit wheel dataset, code as a private dataset); dry run on the visible test under 9 h
  Result 2026-11-16 (kernel version 2): 38 min end to end on 4 CPUs, Python 3.13; `check-submission` OK,
  400 molecules. Version 1 failed on a missing cp313 RDKit wheel.
- [x] 3.2 Owner approves; submit; record public LB: approved and submitted 2026-11-16 (kernel version 2, `667b2cb`), public LB 0.142

## 4. Docs

- [x] 4.1 docs/DESIGN.md results and decision row; docs/ARCHITECTURE.md lists the new adapter: both in place 2026-11-16 (DESIGN.md sections 3 and 4; ARCHITECTURE.md lists `library_index.py` and `library_search.py`)
