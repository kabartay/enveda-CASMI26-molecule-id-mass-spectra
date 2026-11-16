# Design log

The experiment log: every decision and measured number, failures included. Rules and data facts live in
[COMPETITION.md](COMPETITION.md) and [DATA.md](DATA.md); code layout in [ARCHITECTURE.md](ARCHITECTURE.md);
planned and finished work in `openspec/changes/`.

## 1. Problem

Rank up to 25 structures per test molecule from its timsTOF MS/MS spectra; MRR@25 on the
tautomer-canonical InChIKey14. Three hidden novelty classes: (1) public spectra exist, (2) in
PubChem/COCONUT without spectra, (3) novel. Plan: win classes 1 and 2, mostly give up class 3.

Leaderboard on 2026-11-16 (owner's notes): 1st 0.549, 10th 0.507, 100th 0.492, median 0.433; best public
notebooks 0.482-0.489. Ranks 10-100 span 0.015, so noise matters.

## 2. Plan

| Step | OpenSpec change | Status |
|---|---|---|
| Layered codebase, metric replica, data access, folds | `establish-clean-architecture` | archived 2026-11-16 |
| Folds and matching on the metric key | `fold-on-metric-key` | archived 2026-11-16 |
| Library search baseline and first LB submission | `add-library-search-baseline` | archived 2026-11-16 (LB 0.142) |
| Validation set that looks like the hidden test (timsTOF, NP-like, test adducts, class mix) | not yet proposed | |
| PubChem/COCONUT formula and mass index as a Kaggle dataset | not yet proposed | |
| Learned re-ranker (LightGBM, MIT) over candidate features | not yet proposed | |

## 3. Decisions

| Date | Decision | Why | Evidence |
|---|---|---|---|
| 2026-11-16 | Local metric copied from the official notebook; RDKit pinned to 2026.3.3 | Canonical tautomers change between RDKit releases | doctest cases reproduced in `tests/adapters/test_rdkit_structures.py` |
| 2026-11-16 | Clean architecture: domain / application (ports) / adapters / interfaces | Swap generators and rankers per experiment; same code locally and on Kaggle | `openspec/changes/archive/2026-11-16-establish-clean-architecture` |
| 2026-11-16 | Folds by salted hash of the structure key, 5 folds | No fold file, works while streaming | `tests/domain/test_candidates_scoring_folds.py` |
| 2026-11-16 | Adoption rule: paired bootstrap CI > 0 and every fold gains | Same rule as the filament entry; LB too coarse | `casmi.application.evaluate.adoption_rule` |
| 2026-11-16 | Do not execute the downloaded metric notebook in tests | Downloaded code is untrusted; its doctest cases are copied by hand instead | |
| 2026-11-16 | Library search evaluated under the `class1` protocol | Structure-disjoint folds give it 0 by construction | `openspec/specs/validation` |
| 2026-11-16 | Folds and matching on the metric key, via a per-SMILES cache | Shipped-key folds split 1,265 tautomer groups the scorer merges across folds | `openspec/changes/archive/*-fold-on-metric-key`, docs/DATA.md |

## 4. Results

| Date | Pipeline | Set | MRR | Notes |
|---|---|---|---|---|
| 2026-11-16 | fallback only (`C`) | visible test | 0 (by construction) | `predict` + `check-submission` pass |
| 2026-11-16 | library search, max, 10 ppm (baseline) | np-examples, 5 folds, class1, 250 | 0.9003 | recall@25 0.992; per fold 0.952 0.940 0.835 0.865 0.909 |
| 2026-11-16 | library search, spectrum_mean, 10 ppm | same | 0.9227 | +0.022, CI +0.002 to +0.044; fold 1 -0.010: not adopted |
| 2026-11-16 | library search, top3, 10 ppm | same | 0.9142 | +0.014, CI +0.000 to +0.029; folds 1, 3 lose: not adopted |
| 2026-11-16 | library search, max, 5 / 20 ppm | same | 0.8793 / 0.8954 | both significantly worse than 10 ppm |
| 2026-11-16 | library search, max, 10 ppm | enveda-180, 5 folds, class1, 1,000 | 0.0095 | 988 structures have no other-library spectra |
| 2026-11-16 | library search, max, 10 ppm (kernel v2, `667b2cb`) | public LB | 0.142 | first submission; public notebooks 0.482-0.489, median 0.433 |

## 5. Findings

- 2026-11-16: the shipped `inchikey14` differs from the metric key for 4,467 of 277,566 training SMILES
  (1.6%, MEASURED on all; a first 2,000-row look said 5.4% but was not a random sample). 1,541 metric
  keys merge 3,167 shipped keys; with shipped-key folds 1,265 of those groups were split across folds,
  so a held-out query could find its own tautomer in the library. Details in docs/DATA.md.
- 2026-11-16: `enveda-np-examples` fold 0 has 50 structures and 243 spectra with metric-key folds
  (245 with shipped-key folds) (MEASURED).
- 2026-11-16: streaming train for one library peaks at 4.8-5.1 GB RSS (MEASURED).
- 2026-11-16: key cache build: 660 s wall with 6 workers, 0.47 GB RSS (MEASURED). RDKit keying: median
  1.0 ms, p99 119 ms, max 0.56 s per SMILES (SUBSAMPLE of 2,000).

- 2026-11-16: structure-disjoint folds make library search score 0 by construction: the held-out
  answer is never in the library. Class-1 test molecules are new timsTOF measurements of structures with
  public spectra, so library search is evaluated with the `class1` protocol (hide only the query library's
  spectra of the held-out fold); `disjoint` stays for classes 2 and 3.
- 2026-11-16: library index build: 2,406,888 spectra, 272,624 structures, 52.6 M peaks, 1,035 s wall,
  167 s CPU, peak footprint 6.2 GB, 464 MB on disk (MEASURED; the machine was swapping, so wall time
  is pessimistic).

- 2026-11-16: class-1 library search on np-examples reaches MRR 0.90-0.92 (250 molecules, MEASURED);
  the best correct reference always comes from a public library, never from enveda-180, so this is not a
  same-instrument near-duplicate effect.
- 2026-11-16: library search alone scores 0.142 on the public LB (MEASURED). If it kept its held-out 0.90
  on class 1, class-1 molecules would be about 16% of the public split (INFERRED, not measured: the hidden
  class mix and class-1 transfer are both unknown). Public notebooks reach 0.48-0.49, so about 0.34 of
  MRR comes from something library search does not do: candidates for structures without training
  spectra (class 2 and 3). This replaces the earlier reading that the class mix alone explains the gap.
- 2026-11-16: 988 of 1,000 sampled enveda-180 structures have no spectra in any other library. enveda-180
  is the natural evaluation set for class-2 retrieval (formula and mass to PubChem/COCONUT candidates).
- 2026-11-16: with 50 molecules per fold, one molecule moving down one rank costs a fold ~0.01, so the
  every-fold-gains rule rejected spectrum_mean (+0.022, CI above zero) on one molecule of fold 1. The rule
  stays as pre-registered; more test-like queries per fold would make it less brittle.

## 6. Ideas not yet tried

- Pre-trained spectrum embeddings (DreaMS) for library search and as re-ranker features.
- Formula annotation (SIRIUS / MIST-CF style) to narrow class-2 retrieval.
- Fragment-tree or in-silico fragmentation scores for candidates without reference spectra.
- Modified cosine against references of other adducts of the same structure.
- Per-library cache files to cut the 4.8 GB streaming peak.
- spectrum_mean aggregation: best MRR in the first sweep but not adopted; re-test once there are more
  test-like queries (e.g. as a re-ranker feature rather than the score).
