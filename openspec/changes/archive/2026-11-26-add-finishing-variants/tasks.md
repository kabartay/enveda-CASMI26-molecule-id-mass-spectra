## 1. Finishing variants

- [x] 1.1 `TailPriorRanker`, `Variant`, `parse_variant` in `casmi/application/finishing.py`. Verify: `.venv/bin/python -m pytest tests/application/test_finishing.py`
- [x] 1.2 `predict --variant` writes one file per variant; the main file equals the previous `predict` output. Verify: local run on the visible test, `cmp` against the v8 output, `check-submission` on every file (2026-11-25: main byte-identical to v8, five variants OK, 2,426 s, 3.5 GB peak)
- [x] 1.3 Submission notebook writes the variants. Verify: Kaggle run completes, every file passes `check-submission` (2026-11-26: casmi26-submit v8-v10 completed; local variant files pass check-submission)

## 2. LB

- [x] 2.1 Owner-approved submissions of the chosen variants; public LB of each in `docs/DESIGN.md` (2026-11-26: lead80 0.289, tail15 0.283, net35 0.291 vs v8 0.289)

## 3. Documentation

- [x] 3.1 DESIGN.md results rows and findings; SUBMISSION.md: how to submit a variant file (2026-11-26: DESIGN results rows; SUBMISSION VARIANT/TIER_TOP_N/FAST_COMMIT section)
