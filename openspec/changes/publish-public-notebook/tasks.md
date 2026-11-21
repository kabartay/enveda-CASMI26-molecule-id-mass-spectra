## 1. GPU trainer

- [ ] 1.1 `casmi/adapters/fingerprint_torch.py`: same model, loss, sampling and `.npz` output as `fingerprint_model.train`; device auto (cuda, mps, cpu). Verify: `pytest tests/adapters/test_fingerprint_torch.py` (a torch-trained model loads in `FingerprintMLP` and scores the right candidate)
- [ ] 1.2 Parity: fold models (2048 wide, synthetic 0.05, 120 epochs) trained on MPS; fingerprint-only MRR within 0.02 of the numpy 0.513. Verify: `fp_only_mrr.py` on the disjoint dump

## 2. In-run pipeline

- [ ] 2.1 `notebooks/public/` script: caches, GPU fingerprint models (5 folds + full), class1 and disjoint dumps, ranker, predict, check-submission; time per step logged. Verify: a reduced local run (2 folds, few molecules) end to end
- [ ] 2.2 Public datasets staged by a package script: code (MIT) and clean caches with licence and attribution text; nothing derived from competition data. Verify: file list reviewed against CLAUDE.md

## 3. Write-up

- [ ] 3.1 Findings sections with measured numbers and their DESIGN.md sources: offline vs LB (v3-v7), rank-1 protection, tie leak, fingerprint study, licence notes. Verify: every number traced to DESIGN.md

## 4. Run and publish

- [ ] 4.1 Kaggle GPU run of the notebook as it will be published; owner-approved submission; public LB recorded
- [ ] 4.2 Owner approval, then datasets and notebook made public
