## 1. GPU trainer

- [x] 1.1 `casmi/adapters/fingerprint_torch.py`: same model, loss, sampling and `.npz` output as `fingerprint_model.train`; device auto (cuda, mps, cpu). Verify: `pytest tests/adapters/test_fingerprint_torch.py` (a torch-trained model loads in `FingerprintMLP` and scores the right candidate)
- [x] 1.2 Parity: fold models (2048 wide, synthetic 0.05, 120 epochs) trained on MPS; fingerprint-only MRR within 0.02 of the numpy 0.513. Verify: `fp_only_mrr.py` on the disjoint dump

## 2. Notebook and datasets

- [x] 2.1 `notebooks/public/` script: competition data in, caches built in the run, predict with the published models, check-submission; time per step logged. Verify: local run on the visible test
- [x] 2.2 Three public datasets staged by a package script: code (MIT), external caches (CC0 / CC BY / CC BY-SA, with attribution text), models (CC BY-NC 4.0, with attribution to the competition data). No raw competition data, no cache built from it. Verify: file list reviewed against CLAUDE.md

## 3. Write-up

- [x] 3.1 Findings sections with measured numbers and their DESIGN.md sources: offline vs LB (v3-v7), rank-1 protection, tie leak, fingerprint study, licence notes. Verify: every number traced to DESIGN.md (2026-11-27: Findings 1-4 and licence table; every number found in docs/DESIGN.md or docs/DATA.md; Finding 4 added in the source, not yet pushed)

## 4. Run and publish

- [x] 4.1 Kaggle CPU run of the notebook as it will be published; owner-approved submission; public LB recorded
- [x] 4.2 Owner approval, then datasets and notebook made public
