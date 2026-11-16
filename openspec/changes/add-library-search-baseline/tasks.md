## 1. Generator

- [x] 1.1 Reference index: neutral mass per structure (from formula via the key cache of `fold-on-metric-key`), mass-sorted per mode. Verify: `pytest tests/adapters/test_library_search.py` (hand-built references instead of a tiny parquet; sorting, window, peaks_of, save/load, masks): passed 2026-11-16
- [x] 1.2 `LibrarySearchGenerator` with ppm window, cleaning config, cosine floor, max aggregation (also `top3`, `spectrum_mean`), on the vectorised `cosine_many` (agrees with greedy `cosine` within 0.02 in `tests/domain/test_peaks.py`). Verify: `pytest tests/adapters/test_library_search.py`: passed 2026-11-16
- [x] 1.3 Mass-only fallback. Verify: `test_no_peak_overlap_falls_back_to_most_measured`: passed 2026-11-16

## 2. Evaluation

- [ ] 2.0 `python -m casmi build-library-index`; record spectra, peaks, time, peak RSS
- [ ] 2.1 `python -m casmi evaluate --fold 0 --protocol class1` with queries from enveda-np-examples, and from enveda-180 (`--max-queries 500`); record MRR, recall@25, time, peak RSS
- [ ] 2.2 Sweep ppm window (5, 10, 20) and aggregation (max, sum of top-3) on fold 0 only; pick one, then run folds 1-4 with it
- [ ] 2.3 Record class-1 versus class-2 behaviour: MRR when the query structure has other-library spectra versus none

## 3. Submission

- [ ] 3.1 Kaggle notebook (offline, rdkit wheel dataset, code as a private dataset); dry run on the visible test under 9 h
- [ ] 3.2 Owner approves; submit; record public LB

## 4. Docs

- [ ] 4.1 docs/DESIGN.md results and decision row; docs/ARCHITECTURE.md lists the new adapter
