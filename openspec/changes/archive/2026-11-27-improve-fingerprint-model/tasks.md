## 1. Measure

- [x] 1.1 `scripts/experiments/fp_only_mrr.py`: fingerprint-only MRR of a dump's pool candidates (disjoint), with fold breakdown; baseline 0.366 on `dump-mix-all-fp`. Verify: `.venv/bin/python scripts/experiments/fp_only_mrr.py runs/dump-mix-all-fp.parquet`

## 2. Train

- [x] 2.1 Epochs: 20 vs 60 on fold-specific models; record loss curves and fingerprint-only MRR (0.365 / 0.400 / 0.413 at 20 / 40 / 60; 60 vs 20 +0.048, CI +0.027 to +0.070, every fold). Verify: `fp_only_mrr.py` on the new dump
- [x] 2.2 Width: hidden (1024, 1024) vs (2048, 2048) at the better epoch count. Verify: as 2.1 (0.467 vs 0.413 at 60, +0.054, CI +0.027 to +0.082, every fold: adopted; flat from 40 to 60)
- [x] 2.3 Training spectra: synthetic_rate 0.2 vs 0.05 (fewer drug-like enveda-180 spectra). Verify: as 2.1 (0.429 vs 0.413 at 60 epochs, +0.016, CI -0.006 to +0.038, folds 1 and 4 lose: not adopted alone)

## 3. Pipeline

- [x] 3.1 Best model as a ranker feature and as a weighted score after the ranker; class 1 must not lose (adoption rule on the class1 dump). Verify: `casmi compare` (as a ranker feature in v5's pipeline: mixed 0.806 -> 0.821, CI +0.001 to +0.027, every fold; class1 0.877 -> 0.890. The weighted-score variant is left for after the LB result)
- [x] 3.2 Kaggle run and owner-approved submission of the best variant; record public LB

## 4. Documentation

- [x] 4.1 DESIGN.md results rows and findings; SUBMISSION.md settings (2026-11-27)
