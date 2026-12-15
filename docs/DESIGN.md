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
| 2026-11-17 | pool + A2 A3 A4 A8 A9 + A6 ranker (kernel v3, `a433ae3`) | public LB | 0.219 | +0.077; check set (mixed) 0.904; public A3 + A4 + GBDT reached 0.266 |
| 2026-11-17 | same, ranker without the prior features (ablation A, kernel v4, `f56db1a`) | public LB | 0.289 | +0.070 over v3; check set (mixed) 0.806 (-0.098): offline and LB move in opposite directions |
| 2026-11-17 | same, plus A5 fp_ll as a ranker feature (ablation B, kernel v5, `80c191f`) | public LB | 0.290 | +0.001 over v4: neutral, as offline (0.8064 -> 0.8064) |
| 2026-11-19 | shared rank ties, ranker also without COCONUT membership and NP-likeness, fame-free pool prior, 300 pool candidates (ablation C, kernel v6, `49ae8ab`) | public LB | 0.272 | -0.018 under v5; check set (mixed) 0.687 |
| 2026-11-20 | v6 with COCONUT membership and NP-likeness back in the ranker (kernel v7, `5682f52`) | public LB | 0.245 | -0.027 under v6, while offline gained +0.038 |
| 2026-11-22 | public notebook v1: v5 pipeline with the A5 h2048s005-e120 model and ranker-noprior-fp2 (submission v8) | public LB | 0.289 | -0.001 against v5: noise, while offline mixed gained +0.014 (CI +0.001 to +0.027). The better fingerprint model does not reach the LB as a ranker feature |
| 2026-11-26 | v8 lists, variant lead80: library match with cosine >= 0.8 pinned at rank 1 (casmi26-submit v8, `aa7d8a7`) | public LB | 0.289 | no change: the ranker already puts such matches first on the public split |
| 2026-11-26 | v8 lists, variant tail15: 0.15 x PubChemLite popularity on ranks 2-25, rank 1 kept (casmi26-submit v9, `8ddb9cb`) | public LB | 0.283 | -0.006: about 1.5 molecule steps; the public +0.010 used PubChem documentation, not PubChemLite counts |
| 2026-11-26 | v8 lists, variant net35: in-test network at lambda 0.35 on the top 25 (casmi26-submit v10, `804f860`) | public LB | 0.291 | +0.002: noise; best public score so far |
| 2026-11-26 | v8 pipeline plus the PubChem tier, 100 candidates per molecule, shipped ranker not trained on them (casmi26-submit v12, `47361b2`) | public LB | 0.229 | -0.060: the largest loss so far. On the visible test rank 1 changed in only 2 of 400 lists (library matches hold it), so the local check could not show this; the hidden test is mostly without library matches, where an untrained ranker meets unfamiliar candidates. Never ship a candidate source the ranker was not trained on |
| 2026-12-05 | v8 pipeline plus the PubChem tier with fingerprint selection (documentation top 100 + fingerprint top 100 outside it), depth 300, ranker-fptier trained on class1 + disjoint + outside dumps (casmi26-submit v13, `689855b`) | public LB | 0.246 | -0.045 against net35 0.291, +0.017 against the untrained tier (0.229). Training on tier answers recovers a little, but the tier still costs more on in-pool molecules than it finds outside the pool. `add-fp-tier` closed; no further tier arms |
| 2026-11-17 | library search, entropy similarity (A1), max, 10 ppm | np-examples, 5 folds, class1, 250 | 0.9181 | +0.018, CI +0.003 to +0.035; folds 1 (-0.010) and 4 (-0.008) lose: not adopted |
| 2026-11-17 | library search, max, mass offset +1.5 ppm, 7 ppm window (A2) | same | 0.8982 | -0.002, CI -0.011 to +0.004: not adopted for class 1; re-test on the pool, where the window size matters |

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
- 2026-11-16: 988 of 1,000 sampled enveda-180 structures have no spectra in any other library.
  CORRECTED 2026-11-17: enveda-180 is not a class-2 evaluation set. The data page calls it synthetic
  drug-like screening compounds, "a different region of chemical space from the test molecules", and none
  of its 182,941 structures is in COCONUT (below).
- 2026-11-16: with 50 molecules per fold, one molecule moving down one rank costs a fold ~0.01, so the
  every-fold-gains rule rejected spectrum_mean (+0.022, CI above zero) on one molecule of fold 1. The rule
  stays as pre-registered; more test-like queries per fold would make it less brittle.

- 2026-11-17: public notebooks, read as text (none executed): six notebooks pulled with `kaggle kernels
  pull`, the two ablation write-ups read in full (`alexchilton/casmi26-0-492-what-moved-the-board-59-arms`,
  `alexchilton/casmi26-lb-0-488-peaks-to-structures-network`, `haideptry/enveda-casmi-2026-fast-spectral-cosine-baseline`).
  - Calibration of our 0.142: a public "library cosine + COCONUT precursor fallback" scored 0.163, and
    adding a confidence gate 0.193. Analogue propagation (mass-shifted matches carrying related scaffolds,
    weighted by Tanimoto) + MetFrag-lite fragment explanation + a GBDT ranker reached 0.266; adding a
    spectrum-to-fingerprint network 0.300-0.336. So COCONUT candidates alone are worth about +0.02, and the
    big steps are analogue propagation, fragment scoring and a learned fingerprint.
  - 0.46-0.49 is one shared pipeline: 103 of 112 public notebooks at 0.460+ (2026-10-28) attach the same
    asset collection. Channels: training-library search, a PubChem candidate channel, ICEBERG and GLACIER
    forward models (ms-pred, simulated spectra for candidates), two-engine fusion, a neural
    spectrum-candidate scorer fused by reciprocal rank (weight 0.25 on rank 1, 0.75 on ranks 2-25), a
    PubChem popularity prior (log(1+SIDs) + log(1+PMIDs)) on ranks 2-25, a timsTOF mass-accuracy prior,
    an untrained fragment check, external spectral libraries (MassBank harmonized, a CC0 "extlib") that
    promote a match with cosine >= 0.80 to rank 1, and an in-test molecular network (test spectra linked
    at modified cosine >= 0.6 with >= 6 peaks; neighbours' candidates lift each other's by Tanimoto).
  - Knobs on that pipeline move the board by at most +0.006; rank 1 is where it gains and loses (letting a
    neural score move the leader lost 0.02-0.11). The public split is about 125-130 molecules (31%), so one
    rank-2 to rank-1 move is about 0.004 and the board is coarse. Leader 0.549; no member of the top ten
    teams has a public notebook, so the top uses something not public.
  - Licences: that shared asset collection is CC BY-NC-SA 4.0 with per-folder licences, and NPAtlas is
    CC BY-NC 4.0. This entry builds its own channels from primary sources with clear licences (COCONUT CC0,
    LOTUS CC0, PubChem, MassBank) and copies no public-notebook code.

- 2026-11-17: candidate-recall ceiling of COCONUT (November 2026 release, CC0, 738,793 rows, 479,689
  distinct InChIKey first blocks; proxy match on the InChIKey first block, `scripts/experiments/candidate_recall_ceiling.py`,
  MEASURED). Share of each library's structures in COCONUT: enveda-np-examples 0.944, masaryk 0.831,
  mona 0.767, msdial 0.750, riken 0.732, drug_plus 0.710, massbank 0.594, gnps 0.346, spectraverse 0.217,
  pluskal_ms2 0.158, enveda-180 0.000. Only 23,723 training structures are in COCONUT; 455,966 COCONUT
  structures are not in training. Gate passed: for natural products COCONUT holds the answer about three
  times in four, and for the test's own pipeline (np-examples) 94%.
- 2026-11-17: mass window in a COCONUT + training pool (MEASURED): np-examples structures have 25 / 57 /
  125 / 213 candidates at p25 / median / p75 / p90 within 10 ppm (48 median at 5 ppm). A random order of
  57 candidates gives MRR about 0.07, so the ranking within the window is the hard part.
- 2026-11-17: class-2 evaluation set: natural-product structures held out structure-disjoint (np-examples
  first, then riken, mona and msdial structures that are in COCONUT), with the pool = COCONUT + training
  minus the held-out fold.

- 2026-11-17: timsTOF precursor offset (A2, `scripts/experiments/mass_offset.py`, MEASURED on test-like
  spectra): np-examples median +1.54 ppm (n = 1,183; [M+H]+ +2.00, [M-H]- +0.57, formate +0.19), 99% within
  +/-6.3 ppm of the median and +/-6.5 ppm of zero; enveda-180 median +0.99 ppm (n = 821,960; [M+H]+ +0.72,
  [M-H]- +2.48). The public claim of +1.4 ppm holds for np-examples. The offset depends on adduct and
  library, so a single correction is modest; the useful part is the tighter window (+/-7 ppm around the
  offset keeps 99%, against +/-10 now).
- 2026-11-17: entropy similarity (A1) and spectrum_mean both gain about +0.02 on class1 with CIs above zero
  and both fail the every-fold condition on one or two folds of 50 molecules. Decide both again on a
  larger class-1 query set (step 6) before adopting.

- 2026-11-17: external MassBank 2026.11 index (A9, MEASURED): 102,635 records with CC0 / CC BY / CC BY-SA
  licences (41,908 NC records dropped), 94,124 usable MS2 spectra, 94,117 indexed, 8,398 structures, built in
  1,615 s under heavy load. 995 MassBank structures are not in train (928 with test-adduct spectra). No
  Enveda records; MSBNK-CASMI_2012/2016 are earlier public contests, not this test set.
- 2026-11-17: A5 CPU fingerprint models trained on Kaggle (`muhakabartay/casmi26-train-fp`, CPU, 20 epochs,
  MEASURED): six models (fold0-4 excluded, full), 18 MB each; kernel wall time 7,255 s (about 2.0 h,
  including the key cache and index build), about 38-40 s per epoch on about 99.6k sampled spectra (47 s
  on 124k for the full model). BCE fell from 0.077 (epoch 1) to 0.060 (epoch 20) on every fold, still
  falling slowly, so more epochs fit in the 9 h limit if A5 passes. Ranking effect pending (pool checks 5).
- 2026-11-17: COCONUT metric-key cache build is the bottleneck: 140 ms per structure under the shared
  machine's load (about 270), 738,793 rows, 6 workers, no progress output. MEASURED: 15,221 s (4.2 h),
  5 rows without a key, 473,151 distinct metric keys, peak RSS 0.9 GB, 17.6 MB parquet.
  A rebuild should log progress and could run on a Kaggle CPU kernel (COCONUT is external, not competition data).
- 2026-11-17: pool checks batch 1 (`pool_checks.sh`, np-examples, 5 folds, MEASURED). Recall ceiling on metric
  keys: np-examples 0.996 in COCONUT (0.944 on the InChIKey proxy), riken 0.793, mona 0.816, msdial 0.804,
  gnps 0.370, enveda-180 0.000. Disjoint + pool baseline MRR 0.172 (recall@25 0.672, 0.84 s/molecule).
  A2 (+1.5 ppm offset, 7 ppm) 0.183, +0.012 (CI +0.006 to +0.018), every fold gains: ADOPT for pool retrieval.
  A3 (analogues) 0.182, +0.011 (CI +0.006 to +0.016): ADOPT, but 4.5 s/molecule. A4 (fragments) 0.193, +0.021
  (CI +0.013 to +0.032): ADOPT. A3 + A4 0.203, +0.032 (CI +0.020 to +0.045), recall@25 0.752: ADOPT.
  class1 with the pool 0.900 -> 0.903, no fold drops (task 3.3 met).
- 2026-11-17: A6 trained on disjoint queries alone reached 0.806 (from 0.203). Under disjoint the answer is never
  a training structure by construction, so "no training spectra" separates it: ranking only the pool candidates
  without training spectra by the pool score gives 0.775 with no learning. That is also true of a real class-2
  molecule (its structure is not in train), so the signal is usable only if the ranker can tell a class-1 query
  from a class-2 one; trained on disjoint alone it cannot. Inside the zero-spectra candidates (answer vs others,
  means): COCONUT entries 8.8 vs 1.8, annotation level 4.4 vs 2.9, analogue Tanimoto 0.56 vs 0.31, fragments
  explained 0.64 vs 0.46. The first two partly reflect that np-examples are well-known curated natural products;
  whether the test set shares that bias is unknown until the LB says so.
- 2026-11-17: pool checks batch 2 (`pool_checks_2.sh`, MEASURED): mixed set of 250 class1 + 250 disjoint queries
  (same molecules, both situations), A3 + A4 features. A6 leave-one-fold-out 0.554 -> 0.825, +0.271 (CI +0.234 to
  +0.308), every fold gains: ADOPT. Split: class1 0.906 -> 0.893 (-0.013), disjoint 0.203 -> 0.757. The 50/50 mix is
  an assumption; the LB baseline (0.142, library only) suggests the test is mostly class 2, where A6 matters more.
  A7 leader-safe rank 1 on top of A6: tau 0.8 0.789 (-0.036, CI -0.052 to -0.019), tau 0.9 0.806 (-0.019, CI -0.030
  to -0.009): do not adopt. A high-cosine library match to a training analogue is often wrong for a class-2
  molecule (disjoint 0.757 -> 0.683 at tau 0.8), and A6 already keeps class1 at 0.89.
- 2026-11-17: pool checks batch 3 (`pool_checks_3.sh`, disjoint, MEASURED). A8a PubChemLite as extra candidates
  without popularity: 0.1717 -> 0.1715 (-0.0002): no gain on np-examples, which are already 99.6% in COCONUT; its
  value is for queries outside COCONUT (riken, mona). A8b popularity log(1 + PubMed) + log(1 + patents) on top:
  weight 0.1 0.231 (+0.059, CI +0.044 to +0.077), weight 0.3 0.233 (+0.062, CI +0.044 to +0.082), every fold gains
  at both: ADOPT, weight 0.1 (same gain, smaller weight; the two were not compared head to head). The same caveat
  as COCONUT entries applies: np-examples are well-known compounds, and popularity rewards exactly that. In the
  final pipeline popularity enters A6 as a feature (`pool_popularity`), so A6 is retrained with it.
- 2026-11-17: pool checks batch 4 (`pool_checks_4.sh`, MEASURED). A9 external MassBank on class1: 0.9003 -> 0.9003,
  no molecule changes: the non-regression condition holds. Its gain cannot be measured offline (every validation
  structure is in train); it can only help test molecules among the 995 MassBank structures absent from train.
  Kept in the pipeline as harmless; the LB decides. A10 in-batch network (lam 0.35): class1 0.9003 -> 0.9016
  (+0.001, CI -0.001 to +0.004, fold 2 -0.0001): no harm, not adopted for class1 alone; disjoint with A3 + A4
  0.2033 -> 0.2195 (+0.016, CI +0.006 to +0.027), every fold gains: ADOPT. The validation batch is 250 molecules;
  the test batch is about 400 from the same kind of panel, so links should be at least as common. A10 reorders the
  final list, so in the combined pipeline it runs after A6.
- 2026-11-17: pool checks batch 5 (`pool_checks_5.sh`, disjoint, MEASURED): A5 CPU fingerprint model (fold-specific,
  weight 1) alone 0.1717 -> 0.1702 (-0.002, CI -0.023 to +0.020): do not adopt. With A3 + A4 0.2033 -> 0.1795 (-0.024,
  CI -0.044 to -0.005): it hurts. As an A6 feature: 0.8064 -> 0.8106 (+0.004, CI -0.012 to +0.021), folds 0, 2, 3
  lose: do not adopt. fp_ll does carry signal (answer mean -64.8 vs others -97.5; alone it ranks the zero-spectra
  candidates at MRR 0.431), but analogues (0.548) and fragments (0.469) already carry more of it. A5 is shelved;
  a stronger model (transformer, GPU, more epochs) would be its own change.
- 2026-11-17: `evaluate` and `predict` take `--pool-ppm` and `--pool-offset`, so A2 applies to the pool only
  (A2 on library search was -0.002 on class1). Evaluation dumps now carry each candidate's SMILES, so
  `scripts/experiments/ranker_then_network.py` can run A10 after A6 offline. `predict` warned "library index
  missing" whenever `--external` was off; fixed.
- 2026-11-17: combined pipeline (`pool_checks_6.sh`, MEASURED): pool (7 ppm at +1.5 ppm) + A3 + A4 + A8 (popularity
  0.1) + A9, library search at 10 ppm. Before A6: class1 0.9003 -> 0.9063 (+0.006, only fold 3 moves), disjoint
  0.2033 -> 0.2361 (+0.033, CI +0.021 to +0.046, every fold gains). A6 on the mixed set 0.5712 -> 0.9043; against the
  earlier A6 (A3 + A4 features only, 0.8249) +0.079 (CI +0.056 to +0.104), every fold gains: ADOPT. Split: class1
  0.912, disjoint 0.897. A10 after A6: 0.9043 -> 0.8943 (-0.010, CI -0.017 to -0.003): do not adopt; A10 helped the
  hand-weighted ranking (+0.016) but not the learned one, so it is dropped from the pipeline. Ranker trained on
  every fold saved to data/cache/ranker-all (derived from competition data: private). The disjoint 0.897 is far
  above anything the public LB has shown (best public 0.46-0.49) and rests on np-examples being well-known,
  well-annotated COCONUT natural products (popularity, COCONUT entries, "not in train"); expect the LB to be much
  lower. The LB is the test of how much transfers.
- 2026-11-17: the adopted pipeline ran end to end on the 400 test molecules: locally 2,303 s for `predict` (peak RSS
  4.4 GB), on Kaggle (kernel version 3) 3,343 s for `predict` and about 95 min in all; the two submissions are
  identical. Submitted 2026-11-17 with the owner's approval: public LB 0.219 (MEASURED), from 0.142.
- 2026-11-17: the check set does not predict the LB. Mixed check 0.904 against LB 0.219; the public pipeline with
  the same three steps (analogues, fragments, GBDT) reports 0.266, so ours transfers worse. Likely cause: A6 learned
  np-examples' bias (well-known, well-annotated COCONUT compounds: popularity, COCONUT entries, annotation level
  dominate the zero-spectra split), which the hidden test does not share to the same degree. The public ladder
  (fingerprint network +0.03 to +0.07 on the LB) also suggests A5 was rejected by a biased check, not on merit.
  Next: an LB-calibrated check (step 6), and LB ablations of the prior features, before more offline tuning.
- 2026-11-17: LB ablation A (`add-lb-calibration`), offline: the ranker without score, popularity, COCONUT entries,
  annotation level, annotation types and the PubChemLite flag scores 0.806 on the mixed check (class1 0.871,
  disjoint 0.742), against 0.904 with them (-0.098, every fold loses). Expected: those features carry the
  np-examples bias. Submitted as kernel v4 to see whether the LB moves the other way.
- 2026-11-17: LB ablation B, offline (`lb_ablation_fp.sh`, MEASURED): A5 `fp_ll` as a ranker feature only (weight 0;
  candidate scores and pre-ranker MRR unchanged, class1 0.906, disjoint 0.236). With every other feature: 0.9043 ->
  0.9043 (CI -0.004 to +0.004); fp_ll features take 1.8% of the split gain (score and score_gap 57%). Without the
  prior features: 0.8064 -> 0.8064 (CI -0.011 to +0.010). Neutral offline both ways; models saved as ranker-fp and
  ranker-noprior-fp. Which one goes to the LB as kernel v5 follows ablation A's LB result.
- 2026-11-17: LB ablation A, MEASURED: kernel v4 (`f56db1a`, ranker-noprior; `predict` 3,467 s, about 98 min in
  all) scores public LB 0.289, against 0.219 for v3 with the prior features. The check set lost 0.098 and the LB
  gained 0.070: the prior features (popularity, COCONUT entries, annotation level and types, PubChemLite flag,
  pipeline score) fit np-examples' bias and hurt on the hidden test. The mixed check therefore ranks these two
  pipelines the wrong way round; any decision it made on prior features is suspect until step 6. Ablation B goes
  out as kernel v5 on ranker-noprior-fp (the better base).
- 2026-11-17: LB ablation B, MEASURED: kernel v5 (`80c191f`, ranker-noprior-fp with the A5 model at weight 0;
  `predict` 3,129 s, about 89 min in all) scores public LB 0.290, against 0.289 for v4. Neutral on the LB as
  offline: A5 as a ranker input adds nothing measurable here; the public fingerprint gains (+0.03 to +0.07) come
  from fingerprint-ranked candidates, not from a feature on our candidate lists. Best submission so far: v5.
- 2026-11-18: LB calibration, first look (step 6, MEASURED on `dump-mix-all`). Mixture arithmetic: library search
  alone (v2, 0.142) at class1 MRR 0.90 puts about 16% of the test in class 1; the rest of each LB score then implies
  class-2 MRR about 0.09 for v3 and 0.18 for v4 (if no class 3), a ratio noprior / all of about 2. The np-examples
  disjoint split gives 0.897 / 0.742, a ratio of 0.83. Splitting the 250 disjoint queries into thirds by the answer's
  popularity, COCONUT entries, annotation level or their mean never reverses it: the ratio stays 0.72-0.92 (least
  famous third by the mean: all 0.785, noprior 0.691). So no subset or weighting of np-examples reproduces the LB.
  Reason: every np-examples structure has public spectra (it is a studied compound), and among the pool's
  zero-spectra candidates that shows (answer vs others: in COCONUT 0.996 vs 0.555, in PubChemLite 0.92 vs 0.27,
  popularity 13.9 vs 0.96, NP-likeness 1.42 vs 0.89). A class-2 test answer has, by definition, no public spectra,
  so it lacks exactly these marks. A class-2 check needs answers that are not studied compounds.
- 2026-11-18: leak in the ranker's relative features (MEASURED): `_rank` uses ordinal ranking, so ties are broken by
  row order, which is the pipeline's score order. A feature that is constant in a list (fp_ll when no fingerprint
  model ran; library_cosine 0 for pool candidates) therefore passes the score rank, prior included, to the model.
  ranker-noprior, trained without `score` and without fp_ll, still puts 7.7% of its gain on `fp_ll_rank`; so v4
  was not fully free of the prior. Training and prediction order candidates the same way, so it is consistent, not
  a bug in v4's output; it is a back door that ablations must close (ties should share a rank).
- 2026-11-19: LB ablation C offline (`lb_ablation_c.sh`, MEASURED, mixed check; class1 / disjoint). The owner chose
  the LB as the class-2 judge (step 6 outcome), so these offline losses are expected and are not the decision:
  noprior (v4) 0.806 (0.871 / 0.742); with shared rank ties 0.737 (0.885 / 0.590), so 0.15 of v4's disjoint score
  came through the tie back door; also without COCONUT membership and NP-likeness 0.695 (0.872 / 0.518); and with
  the pool prior reduced to training spectra and mass error (`--prior np_likeness=0 annotation=0 entries=0`,
  popularity 0) 0.654 (0.890 / 0.418). Class 1 holds or improves (0.871 -> 0.890). But the fame-free prior keeps
  the answer among the pool's top 100 for only 201 of 250 disjoint queries (249 before): within the window it
  orders zero-spectra candidates by mass error, which is noise, so it drops answers of any kind. Next: keep 300
  pool candidates (`--pool-max`) and let analogues and fragments choose the ranker's 200.
- 2026-11-19: 300 pool candidates (MEASURED): the answer reaches the ranker for 244 of 250 disjoint queries (201
  with 100); mixed 0.654 -> 0.687 (CI +0.016 to +0.053, every fold gains; class1 0.883, disjoint 0.492). Local
  `predict` 2.4 s per molecule, no slower than before.
- 2026-11-20: LB ablation C, MEASURED: kernel v6 (`49ae8ab`, ranker-c300; `predict` 3,193 s, about 90 min in all)
  scores public LB 0.272, against 0.290 for v5. Removing the rest of the prior costs on the LB too, so the LB has
  an optimum between v3 (full prior, 0.219) and v6 (none, 0.272): popularity, COCONUT entries and annotation hurt
  (v3 -> v4 +0.070), while some of what v4 still saw helps. v6 changed four things at once (shared ties, no COCONUT
  membership or NP-likeness in the ranker, fame-free pool prior, 300 candidates), so the next ablations put back
  one at a time. First candidate: COCONUT membership and NP-likeness, which say "natural product" rather than
  "studied compound", and the test is a natural-product panel.
- 2026-11-20: v6's dumps with COCONUT membership and NP-likeness back in the ranker (`ranker-c300np`, MEASURED):
  mixed 0.687 -> 0.725 (CI +0.022 to +0.055, every fold gains; class1 0.884, disjoint 0.566). Prepared as kernel v7.
- 2026-11-20: kernel v7 MEASURED (`5682f52`; `predict` 3,306 s, about 93 min; it waited 8 h for a Kaggle CPU
  slot): public LB 0.245, against 0.272 for v6. COCONUT membership and NP-likeness act like the fame features on
  the LB: offline +0.038, LB -0.027. LB so far: v2 0.142, v3 0.219, v4 0.289, v5 0.290, v6 0.272, v7 0.245.
  Caution on reading these: the public split is about 125 molecules, so one molecule moving from rank 2 to rank 1
  is about 0.004 and 0.027 is a handful of molecules; the private split (about 70%) decides. v4 kept COCONUT
  membership and NP-likeness and still scored 0.289, so what v6 lost against v4 must sit in the other changes
  (the score order through ties, which carries the old pool prior, or the prior's top-100 cut), but separating
  them costs more submissions on a coarse board. Every LB result so far agrees on one thing: the offline check
  moves the opposite way to the LB on any feature that marks a known natural product.
- 2026-11-20: A5 epochs (`improve-fingerprint-model` 2.1, `fp_epochs.sh`, MEASURED). Fingerprint-only MRR (answer's
  rank among the disjoint pool candidates by `fp_ll` alone; no prior can lift it; `fp_only_mrr.py`): 20 epochs 0.365
  (the Kaggle-trained models gave 0.366), 40 epochs 0.400, 60 epochs 0.413. 60 vs 20: +0.048 (CI +0.027 to +0.070),
  every fold gains; 60 vs 40: +0.013 (CI -0.005 to +0.032). Loss 0.0604 -> 0.0578 -> 0.0565, still falling.
  Locally an epoch takes 5-9 s (6 threads; 38-40 s on Kaggle's 4 CPUs), so a five-fold set of 60 epochs is about
  30-40 min. The falsification bar (less than +0.03 from 3x epochs and 2x width) is already passed by epochs alone.
- 2026-11-20: A5 synthetic rate (`improve-fingerprint-model` 2.3, `fp_sweep.sh syn005 --synthetic-rate 0.05`,
  MEASURED): keeping 5% instead of 20% of the enveda-180-only structures per epoch gives fingerprint-only MRR
  0.376 / 0.412 / 0.429 at 20 / 40 / 60 epochs (0.365 / 0.400 / 0.413 at 0.2). At 60: +0.016 (CI -0.006 to +0.038),
  folds 1 (-0.015) and 4 (-0.006) lose: not adopted alone. Higher at every checkpoint, so it stays a candidate for
  the combined model; it also trains faster (about 300 s per 60-epoch model).
- 2026-11-20: A5 width (`improve-fingerprint-model` 2.2, `fp_sweep.sh h2048 --hidden 2048 2048`, MEASURED):
  fingerprint-only MRR 0.421 / 0.466 / 0.467 at 20 / 40 / 60 epochs (1024 wide: 0.365 / 0.400 / 0.413). At 60:
  +0.054 (CI +0.027 to +0.082), every fold gains: ADOPT. At 40: +0.066 (CI +0.039 to +0.094). The wide model levels
  off after 40 epochs while its training loss keeps falling (0.0502 at 60, against 0.0565 for 1024 wide): the first
  sign of overfitting, so more epochs need the held-out loss (logged per epoch since `9edc818`) or more dropout.
  About 750-800 s per 60-epoch model locally.
- 2026-11-20: A5 epochs beyond 60 (`EPOCHS=120 CKPTS="80 100" fp_sweep.sh e120`, 1024 wide, MEASURED): fingerprint-only
  MRR 0.420 / 0.416 / 0.414 at 80 / 100 / 120 epochs (60: 0.413; same seed, so the first 60 epochs are the earlier
  run). 120 vs 60 +0.001 (CI -0.019 to +0.021), 120 vs 80 -0.006: the narrow model peaks at 60-80 epochs while its
  training loss keeps falling (0.0547 at 120). The owner's rule was "run 300 if there is room for growth"; there
  is none, so 300 epochs were not run. Width beats epochs: 2048 wide at 60 epochs (0.467) is +0.053 over 1024 wide
  at 120 (CI +0.028 to +0.079).
- 2026-11-20: A5 combined, 2048 wide with synthetic rate 0.05 (`EPOCHS=60 CKPTS="30 40 50" fp_sweep.sh h2048s005`,
  MEASURED): fingerprint-only MRR 0.463 / 0.483 / 0.494 / 0.503 at 30 / 40 / 50 / 60 epochs. Against 2048 wide at
  rate 0.2, at 60: +0.036 (CI +0.015 to +0.058), fold 2 -0.009: the every-fold rule does not adopt it, although the
  CI clears zero; best model so far (current A5 0.365). The held-out loss (BCE on 5,000 spectra of the excluded
  fold) is lowest at epochs 27-30 on every fold (0.0662-0.0680) and rises after, while the ranking measure keeps
  rising to 60: the bit probabilities grow overconfident, but the order of candidates still improves. The
  held-out BCE is therefore not the stopping rule; the fingerprint-only MRR at checkpoints is. Still rising at 60,
  so it is trained to 300 epochs (owner: "if room for growth, run 300").
- 2026-11-20: A5 combined to 300 epochs (`EPOCHS=300 CKPTS="90 120 150 200 250"`, MEASURED): fingerprint-only MRR
  0.503 / 0.513 / 0.499 / 0.483 / 0.480 / 0.478 at 90 / 120 / 150 / 200 / 250 / 300. Peak at 120 (+0.010 over 60, CI
  -0.011 to +0.031: a plateau from 60 to 150), then overfitting: 250 and 300 are significantly below 60 (-0.023, CI
  -0.044 to -0.003; -0.024, CI -0.048 to -0.002). Chosen: 120 epochs, 2048 wide, synthetic rate 0.05.
- 2026-11-20: v5's pipeline with only the A5 model replaced (`fp_pipeline.sh`, MEASURED; same pool settings, dropped
  features and ordinal ties as ranker-noprior-fp): mixed 0.806 -> 0.821 (+0.014, CI +0.001 to +0.027), every fold
  gains: ADOPT. Class1 0.877 -> 0.890, disjoint 0.735 -> 0.751: class 1 does not lose. Saved as ranker-noprior-fp2;
  the `full` model (120 epochs, 1,124 s, 44 MB) ships as `fp_models/h2048s005-e120.npz`. Prepared as kernel v8.
  The sigmoid in training overflows for large negative logits (a RuntimeWarning; the result, 0, is correct).
- 2026-11-27: `improve-fingerprint-model` closed. Fingerprint-only MRR (disjoint) went 0.366 -> 0.513 (20 epochs, 1024 wide, synthetic 0.2 -> 120 epochs, 2048 wide, synthetic 0.05); as a ranker feature it gained offline (mixed +0.014) and nothing on the LB (0.290 -> 0.289). Same pattern as v4-v7: offline mixed gains do not predict the hidden test. What is left untried is the fingerprint as a candidate source (fingerprint-ranked candidates, the public notebooks' +0.03 to +0.07), not as a feature on our lists; that is `add-lb-calibration` 3.3 (A5).
- 2026-11-27: A5 as a pool candidate source (`scripts/experiments/fp_source_probe.py`, disjoint np-examples, 250, shipped pool settings, fold models h2048s005-e120, MEASURED; `runs/fp-source-probe.log`). The pool's window holds few structures: median 80, p90 205, max 404 proposable. The answer is in the window for 249 of 250 (99.6%), and the prior's top 100 already holds all 249, so fingerprint-ranked pool candidates cannot add any; the fp top 100 outside the prior's top 100 finds nothing on any fold. As an order the prior beats the fingerprint here (top 1 37.2% vs 28.4%, top 25 96.4% vs 82.8%), the known fame bias of np-examples. Scoring the whole window costs 0.03 s per molecule. Falsified for the pool; the public fingerprint gains come from a larger structure universe (PubChem), which np-examples cannot judge (its answers are in our pool) and which the tier arm showed needs a ranker trained on it.
- 2026-11-27: A1 and spectrum_mean re-decided with the ranker retrained on their features (`scripts/experiments/search_recheck.sh`, same pool, A5 fold models, drops and ordinal ties as ranker-noprior-fp2, MEASURED; `runs/search-recheck-*.log`). Before the ranker both gain on class 1 (MRR 0.9063 -> 0.9241 entropy, -> 0.9287 spectrum_mean) and leave disjoint unchanged (0.2371, 0.2361). After the ranker, mix against mix-fp2-noprior 0.8205: entropy 0.8289, +0.0084 (95% CI -0.0037 to +0.0203), folds -0.0052 / -0.0085 / +0.0216 / +0.0317 / +0.0059; spectrum_mean 0.8104, -0.0101 (CI -0.0212 to +0.0009), every fold loses. Neither adopted; the ranker already recovers what the better library score gives class 1. Entropy also costs 15.6 against 2.3 s/molecule on class 1.
  `add-lb-calibration` 3.3 decisions: A1 no (above); spectrum_mean no (above); A5 as a pool candidate source no (falsified, probe above); A10 no as a default (net35 0.291 against 0.289 on the LB, within noise, no offline gain to back it). No LB arm is spent on any of them: none passes offline, and the tier showed that changing a ranker input without retraining is not a fair LB test.
- 2026-12-04: fingerprint order inside the PubChem tier (`scripts/experiments/tier_fp_probe.py`, 250 held-out np-examples, fold models, MEASURED; `runs/tier-fp-probe.log`): window median 5,412 rows (p90 13,587), answer in the window 96.8%. Recall at 1 / 25 / 100: documentation 42.0% / 70.0% / 84.0%, fingerprint 17.6% / 39.2% / 55.2%, sum of z-scores 46.4% / 72.4% / 85.6%. Documentation top 100 plus the fingerprint's top 100 of the rest: 90.0% (every fold gains, +3.6 to +10.0 points). Scoring the window: 0.5 s per molecule. Opened `add-fp-tier`.
- 2026-12-05: `add-fp-tier` step 3 (`scripts/experiments/fp_tier_ranker.sh`, MEASURED; `runs/fp-tier-ranker.log`). The disjoint dump held no tier answer (every np-examples answer is in our pool and the tier skips pool keys), so the documentation-tier ranker of 2026-11-26 never saw a positive tier example. New protocol `outside`: the fold's answers are removed from the pool, so only the tier can propose them (pre-ranker MRR 0.1997, recall@25 0.740; 239 of 250 answers come from the tier, 230 of them with the tier's COCONUT flag, which 20% of tier rows carry). Depth 300, tier 100 + fingerprint 100: 4.7-5.1 s per molecule, peak RSS 7.4 GB. Ranker trained on class1 + disjoint + outside (ranker-fptier): on the shared molecules against mix-fp2-noprior, c1+d 0.8205 -> 0.8071 (-0.0134, CI -0.0306 to +0.0024, every fold loses), class1 0.8897 -> 0.8769 (-0.0128, CI -0.0289 to +0.0018), disjoint 0.7514 -> 0.7373 (-0.0141, CI -0.0414 to +0.0157); outside 0.8363 (the current pipeline scores 0 there by construction; inflated, since these answers are studied natural products). Trained on class1 + disjoint only, the deeper lists alone cost -0.0088 (CI -0.0236 to +0.0056), so about two thirds of the in-pool loss is the extra distractors and one third the outside examples. np-examples cannot weigh this against the gain on test molecules outside our pool; only the LB can.
  Local run on the visible test with the arm's settings (ranker-fptier, full A5 model, tier 100 + fingerprint 100, depth 300, MEASURED): 2,047 s, peak RSS 4.7 GB, check OK for 400; rank 1 differs from v8 in 1 of 400 (the visible test is library-matchable and cannot show the effect). Owner chose one LB arm (2026-12-05); casmi-code and casmi-extra versioned privately with ranker-fptier.
- 2026-12-06: `add-fp-tier` LB arm (casmi26-submit v13, MEASURED): public 0.246, below net35 0.291 and v8 0.289. Offline the arm lost 0.013 on in-pool molecules; on the LB it lost 0.045, so the gain on test molecules outside our pool, if any, is smaller than the cost of 200 extra distractors per molecule. The `outside` score (0.836) did not transfer: np-examples answers are studied compounds that documentation already ranks well, which the hidden test answers are not. Line stopped (owner rule 2026-12-05: stop if it does not beat 0.291). Notebook constants reset to net35 (`ranker-noprior-fp2`, variant net35, tier off, depth default). Final picks to confirm: net35 (0.291) and v8 (0.289).
- 2026-11-21: public notebooks read again, as text (none executed): `sachchidanandadaki/casmi26` (a 0.495 fork with a
  log of 170 submissions), `inversion/casmi-denovo-tutorial-notebook` (the host's de novo tutorial); the haideptry and
  alexchilton notebooks were read on 2026-11-17. Board on 2026-11-21: leader 0.552, top 20 all above 0.508.
  - Licences, corrected: rule 5.a.3 lets a winning solution use input data or pretrained models with an incompatible
    licence without open-sourcing them, and section 6 allows public external data free to all. So the shared CC BY-NC-SA
    asset collection (`dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`: FPNet, LightGBM rankers, ICEBERG,
    GLACIER, DreaMS, candidate sets from train, COCONUT, PubChem, ChEBI, LIPID MAPS, PubChemLite) does not cost prize
    eligibility, as earlier assumed. Its notebooks need a GPU T4 (the Kaggle GPU quota here belongs to fintfm).
  - How 0.495 was reached: 44 steps, 34 of them copies of newer public notebooks; own changes gave at most +0.006. Of
    60 one-knob arms, 4 gained more than +0.002, 34 lost. Gains: external-library rank-1 overlay at cosine 0.80
    (+0.006), in-test neighbour network at lambda 0.35 (+0.004), neural score on ranks 2-25 only with weights 0.25 /
    0.75 (+0.004), fusing two different pipelines' lists (+0.029, +0.007 early on). Losses: any neural weight that
    reaches rank 1 (-0.020 to -0.047); retraining FPNet with own weights (-0.007 to -0.024 against the shared
    weights); turning the PubChem documentation prior off (-0.035).
  - The documentation prior: the asset author reports that among PubChem structures of one mass the answer is the
    best-documented one for 66% of panel natural products, and the shared pipeline applies it to ranks 2-25 only,
    with rank 1 held by library or fragment evidence. Our v3 put fame features into a ranker that also decides rank
    1, and lost on the LB; the shared pipeline's use differs in exactly that. Untested here: prior on ranks 2-25.
  - The de novo tutorial: a transformer (peak embedder and spectrum encoder, BPE SMILES decoder) trained about 22 min
    on 200k spectra on a T4, sampling 25 SMILES per spectrum, pooled per molecule and deduplicated on InChIKey14. It is
    the only route to class 3 (structures not in PubChem), which every database channel scores 0 on. GPU only.
  - Their own conclusion: knobs no longer move the board; a new signal is needed (a better candidate generator or a
    reranker that sees something the channels do not). The top teams (0.52-0.55) have no public notebook.
- 2026-11-21: twelve more public notebooks read as text by reader agents (dmitriigluzdov's pipeline and data
  notebooks, evgendvorkin, prvsiyan, flexonafft x2, heliosli, baidalinadilzhan, saddamaditya, lucifer19, ozertuu
  0.492). Older versions of other people's notebooks return 403, so version diffs were impossible; authors' own
  version tables were read instead. Measured on the LB by their authors (one public run each, noise about 0.004):
  - Candidate recall dominates: removing PubChem-only candidates (a 105,875,489-structure PubChem tier with
    precomputed fingerprints and documentation counts, `dmitriigluzdov/casmi26-pubchem-popularity-prior`) cost
    0.464 -> 0.409. Our pool has no PubChem tier beyond PubChemLite. Their training-structure screen: 17,356 of
    273,199 training structures in 157-1,159 Da are not in that PubChem tier (a class-3 proxy of about 6.4%).
  - The public ladder (gluzdov pipeline versions): 0.341 two-ranker blend, 0.366 PubChem search + ICEBERG, 0.373
    GLACIER, 0.386 deeper PubChem shortlist + documentation prior, 0.401 two-engine RRF, 0.422 GLACIER alone for the
    final same-formula reorder, 0.440 metric-identity fusion + ICEBERG fallback, 0.455 enriched prior + fold-safe
    FPNet. Forward simulators: ICEBERG +0.013, GLACIER +0.006 (GPU, budgets 5,400 s and 4,000 s).
  - Rank 1 is where scores are lost: neural weight on rank 1 0 / 0.5 / 1.0 gave 0.472 / 0.448 / 0.359; a
    fragment check changing only the leader, run on the pre-neural order, 0.472 -> 0.477; isomer rerankers that
    reorder rank 1 lost (0.414, 0.460). Priors and neural scores are applied to ranks 2-25 only; rank 1 comes from
    library evidence or gated promotion (PubChem top-1 if S >= 6 and pop >= 5, or fingerprint margin > 150).
  - Small, consistent gains: external-library rank-1 overlay at cosine 0.80 (+0.006); in-test network lambda 0.35
    (+0.004); dedup on the scorer's key with fill from other lists (0.477 -> 0.479); PubChem pool prior
    pop = ln(1+SIDs) + ln(1+PMIDs) at 0.15 on stored candidates only (+0.010).
  - Retraining the shared FPNet with own weights lost every time (0.418-0.443 against 0.456); a long-schedule
    neural model gained offline (0.484 -> 0.718) and lost on the LB (-0.019). Offline panels on np-examples
    overstate, as found here.
  - The 0.486 / 0.492 titles carry no score evidence; 231 teams sit at exactly 0.477.
  Ideas for this entry, ranked: (1) PubChem-tier candidates from the public data dataset (read as data, no code),
  scored by our fingerprint model; (2) restrict priors and fingerprint scores to ranks 2-25, rank 1 from library
  evidence; (3) dedup and fill on the metric key; (4) A10 network on the LB; (5) forward simulation is GPU-heavy
  and needs third-party models: only if the owner rents GPU after (1)-(4) show progress.
- 2026-11-21: A5 trained on the M3 Max GPU (`fingerprint_torch.py`, `--trainer mps`; `EPOCHS=120 CKPTS=60
  fp_sweep.sh mps-h2048s005`, MEASURED). Training losses match the numpy run (epoch 120: train 0.041, held-out
  0.068); 2-4 s per epoch, 31 min for the five fold models against about 90 min for numpy. Fingerprint-only MRR:
  0.470 at 60 (numpy 0.503, -0.033) and 0.493 at 120 (numpy 0.513, -0.020); per fold at 120 0.466 / 0.577 / 0.493 /
  0.499 / 0.438 against 0.479 / 0.573 / 0.522 / 0.533 / 0.464. The parity bar (within 0.02 at 120) is met only just,
  and MPS is lower on 4 of 5 folds at both checkpoints, so a small systematic gap is possible; the only intended
  difference is the dropout masks (torch's generator), and the 1-epoch test at dropout 0 matches numpy to 1e-4.
  Decision: MPS for sweeps and comparisons (each arm on the same trainer); the shipped model stays the
  numpy-trained `h2048s005-e120`. A model that will ship from MPS is first checked against its numpy twin.
- 2026-11-22: public notebooks read as text (none executed), by reader agents: goodpjw2008 "Stack + APRIOR + UNIQ"
  (0.498), its two re-wrappings ozertuu "Dual-Neural & Physical Isomer" and alexchilton "What moved the board: 66
  arms" (same code, relabelled; alexchilton adds its submission log), sachchidanandadaki/casmi26 again (changed since
  2026-11-21: one unscored rule added), hananfish "LOTUS verify", prvsiyan "forward simulators CPU check". Authors'
  own LB numbers (one public run each, noise about 0.004 = one molecule from rank 2 to 1 on about 125 molecules):
  - APRIOR, the one new gain (0.495 -> 0.498): one LightGBM classifier per adduct ([M+H]+, [M-H]-, [M+CH2O2-H]-,
    [M+Na]+; 300 trees, 60,000 sampled enveda-180 molecules of 182,941; features Morgan counts r2 1,024 bits, 22
    acid/base SMARTS counts, 11 RDKit descriptors; held-out ROC AUC 0.946 / 0.903 / 0.824 / 0.751) predicts which
    adducts a structure is recorded with. Candidate score ll = sum y ln p + (1-y) ln(1-p) over the molecule's
    observed adducts, p clipped to [0.001, 0.999]; list order -1.5 ln(rank) + 0.5 ll on ranks 2-25 only. The same
    prior allowed to change rank 1: 0.459 (-0.036), although it gained offline (+0.0024, 16 right and 6 wrong
    rank-1 changes). CPU only and trained on train.parquet: it transfers here, as a ranker feature or a 2-25 reorder.
  - UNIQ (one structure per test molecule; a rank-1 structure claimed by several molecules stays with the one whose
    spectra best match its training spectra, cosine >= 0.60 and a lead >= 0.05): 0.495 -> 0.495, no gain.
  - External-library overlay: switched off 0.488 against 0.495 on (worth +0.007); TAU 0.85 -> 0.80 +0.006; the
    offline panel preferred 0.85 by 0.018 while the board preferred 0.80: the panel is not a ruler for it.
  - The 66 one-knob arms: 4 gained more than +0.002, 22 tied, 38 fell; largest gain +0.006, largest loss -0.047.
    Every cross-channel top-2 swap lowered their offline holdout (base 0.7286; -0.018 to -0.030).
  - Visible test vs training: 369 of 400 visible test molecules match a train.parquet spectrum at cosine >= 0.995
    (alexchilton). The visible test is therefore mostly library-matchable; the hidden test that scores is not
    (our v2 library search alone: 0.142).
  - Refuted-leader rule (sachchidanandadaki, R35): demote a training-structure leader whose own training spectra
    match the query below cosine 0.35, promote the first unrefuted candidate of ranks 2-5. Unscored.
  - LOTUS (hananfish): LOTUS structures only set an NP flag in the 2-25 prior and fill empty slots at the tail
    (15 ppm, after PubChem). No score reported. The candidate dataset's licence is not stated (LOTUS upstream CC0).
  - Forward simulators on CPU (prvsiyan): ms-pred (MIT) with MassSpecGym-trained ICEBERG and GLACIER checkpoints and
    a runner; the notebook has no saved outputs, so CPU feasibility and timing are not shown.
  - Licences stated by the 0.498 authors: GNPS extlib, FR 3-25 set, v4g assets, MassBank-harmonised library CC BY-NC-SA
    4.0; models trained on competition data CC BY-NC 4.0; takumuhata extlib CC0.
  Transfer ranking for this entry: (1) external-library rank-1 overlay at cosine 0.80 with >= 4 matched peaks and a
  10 ppm + 0.002 Da precursor gate (+0.006 to +0.007, our MassBank index is smaller than their GNPS one); (2) every
  prior and the fingerprint score on ranks 2-25 only, rank 1 from library evidence (+0.004; moving rank 1 costs
  0.020-0.047); (3) APRIOR (+0.003, CPU); (4) network lambda 0.35 (+0.004).
  Same day, three more: k3rn3l "v610 fpnet" (the 0.495 notebook plus a last cell: a SpecMol transformer predicting
  a 10,226-bit fingerprint, Tanimoto to each candidate, re-sort by z(-ln rank) + 0.60 z(Tanimoto) with rank 1
  locked; no score), dennis6886 (titled 0.468 but in fact another copy of the 0.498 APRIOR notebook), huichieh
  "gated tail candidates" (0.487 base; up to 3 outsiders that are same-formula isomers of the leader may take
  ranks 23-25 on low-confidence molecules; no score). New facts from them:
  - APRIOR offline: -0.0008 on held-out (n=1,478), +0.0023 on NP examples (n=227); its 0.498 against 0.495 is
    +0.003, under one molecule. Its gap is over-confident (a gap of 4 right about 80% of the time).
  - Test composition (D cell 45): the visible test keeps about 3.0 spectra per molecule against 6.3 in training;
    [M+H]+-only molecules are 64.5% of the test against 55.4% of training; test molecules come from the same
    timsTOF campaign as enveda-180. In a commit run the visible molecules are copies of training spectra, so every
    leader has library match 1.0: a local or commit run on the visible test checks mechanics, never the score.
  - Retrained fingerprint networks lost on the board (0.418-0.443 against 0.456, seven swaps) although 26.5% better
    on raw Tanimoto offline: offline fingerprint quality does not predict the board, as for our features.
  - Run-to-run noise of the same code about 0.002 there (time guards skip optional stages).
  - Older tail rescues: 3-slot rescue 0.468 -> 0.468 and 0.477 -> 0.471; wider rescue -0.009.
- 2026-11-22: public notebook, local run on the visible test against the staged public datasets
  (`run_public_local.sh`, 6 workers, MEASURED): setup 2 s, structure keys 277 s, library index 98 s (peak RSS 5.6 GB),
  predict 1,311 s, check 1 s; 1,689 s in all; `check-submission` OK, 400 molecules. Datasets casmi-public-code /
  -extra / -models uploaded public (owner approval 2026-11-22); notebook pushed private as
  `muhakabartay/casmi26-why-your-cv-lies-cpu-only-pipeline` v1. Owner: its output is submitted as v8 (same
  pipeline and models as the prepared kernel v8), and the notebook goes public after its score is filled in.
  Kaggle commit run of v1 (4 CPUs, MEASURED): setup 19 s, structure keys 1,910 s, library index 218 s (peak RSS
  2.6 GB), predict 3,134 s, check 2 s; 5,282 s (88 min) in all. Against the local run on the visible test: rank 1
  identical for 400 of 400 molecules, 395 lists identical, the other 5 reorder lower ranks with the same candidates.
  The owner submitted it from the Kaggle page (submission 58701248, 04:10 UTC): this is v8.
  v8 public LB 0.289 (MEASURED), against 0.290 for v5: the new A5 model (+0.014 offline, CI +0.001 to +0.027)
  moves nothing on the LB (-0.001, under one molecule). The published models stay (no re-upload for noise).
  v2 (text only: score filled in) pushed public at 14:39 UTC after 46 tries against the 5-session CPU limit.
  Its run (MEASURED): 6,485 s (108 min, slower Kaggle machine; same code), check OK for 400 molecules. Against the
  local run: rank 1 identical for 400 of 400, 395 lists identical, 4 reorder ranks 4-22, 1 swaps one candidate.
  Notebook and the three datasets open without login (HTTP 200).
- 2026-11-27: public notebook v3 (text only: Findings 4 and 5 added; code cells unchanged, checked by diff) pushed public with owner approval. Its run (MEASURED): 5,385 s (90 min), library index 237 s, predict 3,125 s, check OK for 400 molecules.
- 2026-11-25: 19 more public notebooks, three discussion posts and a school project read as text by reader agents
  (none executed; findings files kept outside the repo). Board: titles claim 0.509-0.516. Author-measured LB only
  (noise: one rank-2-to-1 move about 0.004 on about 125 public molecules, reruns +/-0.002; private split about 2.2x
  larger):
  - The 0.512 / 0.515 / 0.516 scores (rajrajak99, adityaraj0612) appear only in titles; 0.515 and 0.516 differ in one
    token (rank-1 insertion margin 1.25 against 1.15). Claims without evidence.
  - Virtual natural products (ishankarnick, CC BY-NC-SA data): 47.7M single-step derivatives (45 rule transforms:
    methyl, hydroxyl, acetyl, sugar, double bond) of the 710,701-structure public pool, minus the pool. Window -3.0 to
    +4.6 ppm, about 2,800 rows per molecule, scored by z(fingerprint logit) + 0.25 x a learned prior, top 40 re-ordered
    by two neural scorers; insert only above an incumbent by margin 1.0 (1.5 for rank 1), at most 10 per molecule;
    only on molecules with a library match >= 0.825, an external rank-1 change or a negative-mode spectrum. LB gain by
    base: +0.008 on 0.492, +0.002 on 0.495, +0.001 on 0.500, +0.004 on 0.505. Small, and only on a strong base.
  - Rank 1 again: APRIOR allowed to change rank 1 0.498 -> 0.459; neural weight on rank 1 0.5 / 1.0 gave 0.448 /
    0.359; an isomer reranker 0.472 -> 0.414; DreaMS analogue rerank without library evidence 0.500 -> 0.472.
  - External-library overlay: off costs 0.007, strict (cosine 0.95) costs 0.007 too; 0.80 beat 0.85 by 0.006. Test
    spectra match library spectra at lower cosine than library spectra match each other.
  - NPX (kozykappa, discussion post): LightGBM p(natural product | stereo-free structure), positives COCONUT / LOTUS /
    NPAtlas, negatives non-NP enveda-180 structures, about 25k each; ranks 2-25 scored -1.5 ln(rank) + 0.35
    clip(logit p, -4, 4); rank 1 moves only when the leader looks synthetic (p < 0.02, in no NP table) and a listed NP
    with p > 0.6 sits on ranks 2-5. 0.501 -> 0.505. E180X (demote train-only enveda-180 structures) +0.001. Both small.
    Relevant to us: our pool prior gives every structure with training spectra +1.0 (`measured`), enveda-180
    synthetics included, and enveda-180 is a different chemical space from the test.
  - Mass: timsTOF centre -1.5 ppm (as our `--pool-offset 1.5`), free band 3 ppm, full penalty at 8 ppm, about 2% of
    answers beyond 5 ppm. The test has no dimers (train 13.3%), is all timsTOF, 24.6% ramped-CE spectra.
  - Dead ends measured on the LB: retrained FPNet swaps 7 of 7 lost; library-only holdouts do not track the LB
    (arsen123: 0.52 offline against 0.140). A school project (kNN fingerprints + COCONUT, LB about 0.25) reported 0.576
    offline from a catalogue holding the answer (98.6% recall) and about 9 spectra per query (test 3.0).
  - Licences (host answers in discussion): third-party weights, CC BY-NC FRIGID checkpoints included, are allowed if the
    solution provides the training script and the permitted data to reproduce them; the user stays responsible.
  - Kaggle scores only `submission.csv`, so one run gives one submission; notebooks commit fast on the visible test
    and run the full pipeline only in the scoring rerun.
  - External libraries: the knowledge-table card says train already holds 99.4% of eligible public MassBank, MoNA, GNPS
    and MSnLib records, so extra libraries add little; of the shared ones only Enveda's own e180-not-in-train (CC BY
    4.0, 14,471 timsTOF spectra, synthetic structures) is licence-clean; the others are non-commercial, undocumented
    or GNPS dumps with NIST-matched rows. Overlay rule as coded: same polarity, precursor within 10 ppm + 0.002 Da,
    sqrt-intensity cosine >= 0.80 with >= 4 matched peaks promotes to rank 1 (old leader to rank 2), 0.72-0.80 inserts
    at rank 2; skipped when the pipeline's own library score is >= 0.90.
  - A comment in the virtual-tier merge code: ranks 3 and below carry about 0.004 of the LB in total. What matters is
    ranks 1-2. The mathleteutd adduct-gated and dual-neural notebooks are unscored; ozertuu's "0.515+" is a target.
    Several notebooks' figures are synthetic (random draws), and some prose contradicts the code.
  Full reader notes: `refs/notebook-findings-2026-11-25/` (git-ignored, local only).
- 2026-11-25: PubChem tier probe (`scripts/experiments/tier_probe.py`, 250 held-out np-examples, 7 ppm, offset 1.5,
  MEASURED): window median 5,412 rows (p90 13,587); answer in the window 96.8%; the answer's documentation rank
  (ln(1+SIDs) + ln(1+PMIDs) within the window) is 1 for 42.0%, <= 25 for 70.0%, <= 100 for 84.0%; generating 100
  candidates takes 0.82 s per molecule (mean). np-examples are studied compounds, so documentation flatters them.
- 2026-11-25: enveda-180 crowding (`scripts/experiments/synthetic_crowding.py`, same queries, disjoint, MEASURED):
  180,611 training structures have spectra only from enveda-180 and are not in COCONUT; they fill 11.9% of the pool's
  top-100 shortlist on average (median 0%), and the answer is in the shortlist 99.6% with or without them. No pool
  change; E180X stays a finishing variant (`e180=1`).
  Plan from this, CPU first: rank-1 protection and ranks 2-25 priors (`add-finishing-variants`), the PubChem tier
  (`dmitriigluzdov/casmi26-pubchem-popularity-prior`, arrays only), the 0.80 overlay and network as variants; the
  virtual tier, NPX and forward simulators only after the base moves.
- 2026-11-26: ranker retrained with PubChem tier candidates (`scripts/experiments/tier_ranker.sh`, top 100 per
  molecule, same features, drops and ordinal ties as ranker-noprior-fp2, MEASURED). Before the ranker the tier
  changes nothing in the top 25: class1 MRR 0.9063 and disjoint MRR 0.2361 / recall@25 0.776, identical to the fp2
  dumps (the tier's hand score, 0.1 pop - 0.05 err, sits below the pool's). The dumps took 8.6 and 8.2 s/molecule,
  against 2.3 and 4.0-4.4 without the tier. After training on the merged dump (500 molecules, 58,969 rows):
  mix MRR 0.8205 -> 0.8241, gain +0.0036 (95% CI -0.0095 to +0.0170), folds -0.0137 / +0.0080 / +0.0146 / +0.0104 /
  -0.0006. Not adopted (CI spans zero, two folds lose). `data/cache/ranker-tier100` is kept, not uploaded.

## 5a. Ideas adopted from public notebooks (2026-11-17)

Read as text, re-implemented in this codebase, adopted only through the adoption rule. Numbers are the
public authors' claims, not ours. Order is the planned order.

| # | Idea | Their evidence | Where it goes |
|---|---|---|---|
| A1 | Entropy similarity (Li et al., Nat. Methods 2021) with entropy weighting of low-entropy spectra (intensity^(0.25+0.25 S) when S < 3), linear intensities, 0.2% floor | "outperforms sqrt cosine" | `domain/peaks.py`, a library-search option; class1 comparison |
| A2 | timsTOF systematic mass offset (+1.4 ppm claimed); window centred on it and tighter (8.5 ppm: class-2 MRR 0.521 -> 0.524); wider fallback (30 ppm) when the window is empty | measured on their panel | measure the offset on np-examples, then a window option |
| A3 | Analogue propagation: one representative spectrum per training structure; query vs references within +/-200 Da, similarity max(direct, shifted by the mass difference); keep the best 100 analogues; candidate score max over analogues of Tanimoto x sim^4 | 0.205 -> 0.266 with A4 and a GBDT; p = 1 / 3 / 4 gave 0.498 / 0.521 / 0.525 | new generator feature; needs fingerprints for the pool |
| A4 | Fragment explanation (MetFrag-style): break 1-2 bonds (skip molecules over 34 bonds), fragment masses +/-2 H, protonated or deprotonated; score = share of sqrt intensity explained within 0.01 Da | part of 0.266 | adapter feature for pool candidates |
| A5 | Spectrum-to-fingerprint network: peaks as tokens (sinusoidal m/z and neutral-loss embeddings), precursor/adduct/instrument/CE token, transformer, Morgan r2/r3 + RDKit path + MACCS bits; candidate score = fingerprint . logits | 0.266 -> 0.30-0.34 | its own change; GPU or a smaller CPU model |
| A6 | Learned ranker on per-molecule features: raw value, rank within the molecule, gap to the molecule's best, z-score, agreement between channels; class-mix sample weights hedged over two priors; 4-seed bagging | +0.003 (hedge), 0.006 seed noise removed | LightGBM change (step 5) |
| A7 | Leader-safe fusion: keep rank 1 when library evidence is strong, let other signals reorder ranks 2-25 only; reciprocal-rank fusion 1/(3+b) + w/(3+n) | rank-1 changes lost 0.02-0.11 on their board | merge rule after A6 |
| A8 | PubChem popularity prior log(1+SIDs) + log(1+PMIDs), ranks 2-25 only | +0.008 on their panel | needs a PubChem extract (licence check) |
| A9 | External spectral libraries (MassBank, MoNA releases) not in train, drop the competition's own subset; promote cosine >= 0.80 to rank 1 | +0.003 | check overlap with train first |
| A10 | In-test molecular network: link test spectra at modified cosine >= 0.6 with >= 6 peaks; candidates gain w^4 x Tanimoto to linked neighbours' top 5; z(-log rank) + 0.35 z(neighbour score) | +0.001 to +0.004 | late, after A6 |

Not adopted: GLACIER/ICEBERG forward models (GPU, heavy), the shared CC BY-NC-SA asset collection, NPAtlas
(CC BY-NC), knob-tuning of the public pipeline.

## 6. Ideas not yet tried

- Pre-trained spectrum embeddings (DreaMS) for library search and as re-ranker features.
- Formula annotation (SIRIUS / MIST-CF style) to narrow class-2 retrieval.
- Analogue propagation: library matches at a mass shift propose candidates related to the matched
  structure (public: the largest single step after library search, 0.205 -> 0.266 with fragment scoring).
- External spectral libraries not in train (MassBank, MoNA releases, GNPS subsets): check overlap with
  train first; drop any rows that are the competition's own subset.
- In-test molecular network: test molecules of one natural-product panel share scaffolds.
- PubChem popularity prior (SIDs, PMIDs, patents) on ranks 2-25; never on rank 1 alone.
- Fragment-tree or in-silico fragmentation scores for candidates without reference spectra.
- Modified cosine against references of other adducts of the same structure.
- Per-library cache files to cut the 4.8 GB streaming peak.
- spectrum_mean aggregation: best MRR in the first sweep but not adopted; re-test once there are more
  test-like queries (e.g. as a re-ranker feature rather than the score).
- 2026-12-06: final picks (owner): net35 (submission 58952651, public 0.291) and v8 (58701248, 2026-11-22, public 0.289). No further LB arms. The CLI cannot select finals; the owner marks both on the Submissions page.
- 2026-12-06: pre-publication audit (CLAUDE.md: nothing derived from competition data tracked). 172 tracked files; `/data`, `/runs`, `refs/`, `submissions/`, `/build` ignored; no data file (parquet, npy, npz, csv, pickle, model, log) ever entered history; no InChIKeys or SMILES literals from the data. `docs/data_first_look.txt` and `docs/experiments/key_mismatch_2026-11-16.txt` hold schema and aggregate counts only. Two visible-test molecule ids (sample_submission head) were redacted from `docs/data_first_look.txt` (`1821d8a`); they remain in history (2 lines). Decide at publication: squash history before making the repo public, or accept the two ids.
- 2026-12-06: public notebooks read as text (refs/public/, never executed). Every public notebook at 0.517-0.526 is one lineage: José Pedro Solano's V66AG (0.517; analog channel + LightGBM weights, about 20 public datasets) -> koushikrudra overlay + kozykappa ICE+GL isomer fusion (ICEBERG/GLACIER forward simulators, 0.521) -> omerfarukmerey STRAT (0.524: in the "weak" group, no library match >= 0.825 and positive mode, 270 of 400 visible molecules, keep the list from before the last three rerankers) -> jnliang e160/e159 (0.526: six neural-physical isomer scorers, rank 1 locked; H1N1 vs AS355 GLACIER policy) -> forks (Özer = e160 repackaged; dennis6886 rank stability = e160 with neighbour cap 8 -> 12, unscored; romantamrazov Spectral Parallax = omer + one cell promoting at most one same-formula challenger to ranks 2-5 in weak lists when ICEBERG and GLACIER both prefer it). The 0.522-0.526 differences are about one molecule of ~125 on the public board. GPU T4, 6.5-8 h scoring run. Omer's ablation: filling ranks 2-9 of weak lists lost 0.003-0.004, so lower ranks are not free (answers sit at ranks 2-4). Top of the LB on 2026-12-06: 0.575. Our best 0.291.
- 2026-12-06: owner decision: final pick 1 = jnliang e160 (public 0.526) run unchanged as private fork `muhakabartay/casmi26-e160-fork` (39 code cells byte-identical to the scored version; internet off; T4, 6.5-8 h scoring run); final pick 2 = net35 (0.291), replacing v8. Blending our lists into e160 was not pursued: the two pipelines do not fit one 9 h session, and Omer's ablation shows ranks 2-9 of their lists are not free. Push waits for a free GPU slot (2 in use).
- 2026-12-06: community repos read as text (WebFetch summaries, second-hand): Mathys-Gouverneur (analysis, stale at 2026-10-23, no own score), ibnmarzuk (library-search baseline, no score), Majyles (0.313 self-reported), sinhaaditya5 (0.916 own class-1 split, no LB), corentinlaudicina (DreaMS, no numbers; its lite port does not reproduce official embeddings), enveda review (GPL-3.0 tool list). Nothing above 0.526 or new enough to build and validate by 2026-12-14. Mathys' notes worth keeping: test is 100% timsTOF; dimer adducts as references +0.020 and log-sum-exp aggregation +0.005 on his own split; soft formula ordering beats hard gating; LB differences under about 0.01 are noise.
- 2026-12-06: public notebook text updated for v4 (LB context 0.517-0.526 / 0.575; Finding 4 row 0.246; new Finding 6: the disjoint check held no tier answers, the `outside` check, LB 0.246). Code cells unchanged (0 non-comment lines in the diff). Not pushed yet.
- 2026-12-06: licences of e160's 23 attached datasets (Kaggle metadata, MEASURED): CC0 5 (jnliang scorers), Apache-2.0 1, CC BY-NC-SA 4.0 7, "other" 7 (ICEBERG/GLACIER: MIT code, MassSpecGym checkpoints; dmitriigluzdov: non-commercial, built partly from competition data), unknown 3 (bgunshui scorer-v2, sanpier catalogue, the official RDKit wheel). NIST: ishankarnick vt0/vtpid state "no NIST data"; taeyangg4 extlib-gnps-full holds no NIST-library spectra but 117 rows from GNPS's public GNPS-NIST14-MATCHES library. Mathys' notes (second-hand) say NIST-matched derivative data is not allowed; residual risk for the e160 picks, owner informed. All public, all used by the 0.52 public notebooks.
- 2026-12-06: GPU slots are shared with Santa; the owner gives the go for each GPU run. Fork push loops stopped before any push (both kernels 404); restart with `scripts/kaggle/push_fork.sh` on the owner's word.
- 2026-12-06: e160 fork v1 commit run (T4, 2,814 s, MEASURED from the log): submission 400 rows; ICEBERG and GLACIER scored 271 of 293 candidates on cuda (non-zero); STRAT weak group 270 of 400; the notebook's own compliance step excludes the 117 GNPS-NIST14-MATCHES rows ("rule 750330", 0 matches used), which settles the NIST question above. Submitted 59451947 at 17:20 UTC (pending; scoring run 6.5-8 h).
- 2026-12-06: public notebook v4 pushed 19:05 UTC (try 24; CPU slots were full) and its commit run completed 20:36 UTC (Kaggle CPU, MEASURED from the log): total 5,417 s (structure keys 1,950 s, library index 233 s, predict 3,211 s, check 2 s). Text-only change, so no new submission was made from it.
- 2026-12-06: read `inversion/casmi-denovo-tutorial-notebook` (text only, not run; GPU T4, no datasets). A de novo baseline: transformer encoder over peaks (sinusoidal m/z embedding, MAX_LEN 128 most intense peaks) and a 6-layer BPE-SMILES decoder (768 wide, 12 heads), trained 1 epoch on a 200k-spectrum cap (~22 min on T4 by its own comment), checkpointed on validation Tanimoto. Predicts 25 sampled SMILES per spectrum, pools a molecule's spectra, drops unparsable, dedupes on InChIKey first block, ranks by generation score. No precursor-mass or formula filter and no library candidates. The saved version has no outputs and states no score. Not adopted: both final picks are the e160/e159 forks run unchanged, and a de novo list could only help molecules outside every candidate list, which is not measured; the one place it would fit is as a filler after a library list, gated on exact precursor mass.
- 2026-12-07: e160 fork submission 59451947 scored public LB 0.526 (MEASURED; same as jnliang's public e160, so the fork reproduces). Scored by 2026-12-07 00:41 UTC at the latest, under 7 h 21 min after submission. It is final pick 1; net35 (0.291) stays pick 2 until the e159 fork scores. e159 fork v1 pushed 21:02 UTC on 2026-12-06 and still QUEUED for a T4 at 00:41 UTC.
- 2026-12-07: public LB rank with the e160 fork: 375th (owner, from the leaderboard page). Many entries sit on the public 0.526 notebooks; ties are ordered by submission time, so this rank says little about the private board. At 01:10 UTC no account kernel used a GPU (santa26-d2-2 complete, d2c-1..4 are CPU, tpu-6 cancelled), yet the e159 fork was still QUEUED: Kaggle is short of T4s, not our slots.
- 2026-12-07: private-safety of the e160 pick (MEASURED from the public leaderboard CSV at 01:12 UTC, 7,020 teams; the rest INFERRED):
  (1) the scoring rerun writes one submission over the whole hidden test, so its private score already exists and no runtime risk is left;
  (2) the board is a crowd on one lineage: 0.524 x527, 0.525 x52, 0.526 x253, 0.527 x47, then thinning to 0.575 (2 teams); 406 teams at >= 0.526;
  (3) ~400 hidden molecules and an unstated split: at ~200 public molecules and a per-molecule RR sd near 0.45 the public SE is ~0.03,
  so 0.524-0.530 variants are not distinguishable and public-tuned knobs (STRAT 0.825, KEEP1, neighbours 12) carry winner's-curse risk;
  (4) identical files get identical private scores and ties go to the earlier submission, so our late copy sits at the bottom of the
  0.526 block. Medal lines at 7,020 teams: gold ~24, silver ~351, bronze ~702. A pick that differs only by public-tuned knobs (e159,
  kozykappa's TOP_NEIGHBOURS 12, rishabh v10) is a weak hedge; a pick that changes ranks for a principled, held-out-validated reason is the
  only way out of the block.
- 2026-12-07: newer public notebooks read as text: kozykappa 0.527 = e160 with analog TOP_NEIGHBOURS 8 -> 12 ("+0.001 on three bases");
  guiwuer kz536, matterhorn NextGen, rishabh "skip weak sims" all e160-lineage late-stage edits. Rishabh v11 adds MergedLib: library
  spectra merged over the query's collision energies for weak molecules, self-validated on held-out np-examples inside the run. Measured
  here: 298 of 1,213 visible-test spectra (25%) are merged [20,40,60] eV acquisitions; np-examples has 2-5 energies on 411 of 1,184.
  Rishabh's notes: public probes put almost all of the weak group's score at rank 1 (ranks 2-25 about 0.001), weak group 270 of 400.
- 2026-12-07: iglovikov (gold zone) public datasets, read from manifests and one small array (INFERRED where stated):
  `casmi26-pubchem-fp` holds 105,875,489 PubChem structures x 1,279 bytes (10,232 selected fingerprint bits, RDKit 2026.03.3), 135 GB,
  plus "delta" 36,303 and "growth" 11,177 rows; `casmi26-vt-fp` holds 47,702,392 rows (the 47.7M one-step virtual natural products of
  the public tier). The second number per store divided by rows is ~52 (pc) and ~68 (vt) bytes, consistent with a SMILES store that is
  not published (its hash `chem` is listed). INFERRED: the gold approach scores fingerprint predictions from spectra against all of PubChem
  plus the virtual NP tier, i.e. candidate coverage for classes 2-3 beyond libraries. The datasets alone are not usable: no structure
  identities, no bit definition beyond a hash, no model, licence unknown.
- 2026-12-07: weak-tail probe (`scripts/experiments/weak_tail_probe.py`, MEASURED, 250 held-out np-examples, fold fp models): a PubChem
  tier tail at ranks 2-25 for weak molecules (best library cosine < 0.825, positive mode; our library top 1 stands in for e160's rank 1).
  Class-1 masking: only 23 weak (20 with library top 1 right); tail MRR over all queries 0.002 (CI 0.000-0.006) in every order.
  Disjoint masking (`--disjoint`, all spectra of the structure hidden): 84 weak (33.6%), library top 1 right for none, answer in the
  window for 81; tail MRR over weak / over all: documentation 0.354 / 0.119 (69 hits), fingerprint 0.092 / 0.031 (27), combined 0.374 /
  0.126 (72), every fold positive. Verdict: not adopted, no GPU run spent. e160 already has a PubChem channel over the same 105.9M rows
  (FPNet ensemble + fold-safe FPNet, documentation prior, 25 proposals when the library match is < 0.90) and a fingerprint-scored 47.7M
  virtual NP tier, and public probes put ~0.001 at its weak ranks 2-25. The documentation order that earns 0.354 on np-examples earns
  nothing there, so np-examples (studied compounds) does not represent the hidden weak group, and our fingerprint order is weaker than
  documentation even here. Dmitrii's fold-safe FPNet ranks 68% of held-out molecules first (33% never-seen NPs); our A5 is not stronger.
  The gold-zone gap (iglovikov: 10,232-bit fingerprints of all tier and VT rows) points at a much stronger spectrum-to-fingerprint model,
  which this probe cannot validate offline and the remaining week cannot build and LB-test with confidence.
- 2026-12-07: iglovikov's stores use FPNet's bit set (MEASURED): `fp_bits` sha256 c3869e86... equals the sha256 of `fp_bits.npy`
  in dmitriigluzdov/casmi26-fold-safe-fpnet (10,226 selected bits, padded to 1,279 bytes per row; source ahmedberatozer/casmi26-v2-pool),
  and the pc store's 105,875,489 rows equal the row count of our PubChem tier (dmitriigluzdov/casmi26-pubchem-popularity-prior, also an
  e160 input). INFERRED: precomputed FPNet fingerprints for every tier and VT row, so FPNet can score whole mass windows instead of a
  shortlist. Whether e160 scores only a shortlist is being checked in its decoded code.
- 2026-12-07: e160's PubChem and VT channels, read from its decoded frozen 0.465 notebook (text only; agent report, code-cited):
  the hypothesis "e160 scores only a documentation shortlist" is REFUTED. PubChem: whole tier window (+-10 ppm), pass 1 scores every
  row on the ECFP4 block of the selected bits and keeps the top 5,000; pass 2 computes the full 10,226-bit fingerprint for those plus
  200 by documentation prior, re-orders by z(fit) + 0.15 x documentation/NP/LOTUS prior, proposes the top 25 outside the pool; the
  delta and growth PubChem stores are unioned in. VT: full fingerprint for every window row (-3.0 to +4.6 ppm), top 50, at most one
  VT answer merged. Fingerprints are computed with RDKit at run time (4 h PubChem timeout, VT budget 6,000 s); only the 0.71M pool is
  precomputed. So iglovikov's precomputed stores buy speed and at most recall below rank 5,000 of the ECFP4 pre-score; the gold gap
  is model quality, not coverage. guiwuer's DreaMS notebooks (DreaMS 1024-d embeddings, block-cosine reorder) claim 0.524 at most.
  Verdict: no cheap lever on top of e160 is left; a stronger spectrum-to-fingerprint model is the only route found, and nothing here
  validates one offline against the hidden weak group.
- 2026-12-07: owner decision: stop here. Finals are the e160 fork (0.526) and the e159 fork once it scores; no further training or GPU work.
- 2026-12-07: e159 fork v1 commit run (T4, 2,776 s, MEASURED from the log): queued 21:02-~01:30 UTC for a T4; submission 400 rows,
  STRAT weak 270 of 400 (changed 0 in the commit run), compliance step excludes the 117 GNPS-NIST14-MATCHES rows (0 used). The output
  listing failed again (no submission.csv fetched), so `push_fork.sh` stopped before submitting; submitted by hand from the log check
  as 59469607 at 02:11 UTC (pending). `push_fork.sh` now falls back to the run log's "SUBMISSION READY ... rows N" line.
- 2026-12-07: e159 fork submission 59469607 scored public LB 0.526 (MEASURED; watcher saw it COMPLETE by 09:37 UTC, under 7 h 26 min
  after submission), equal to e160 on the public board. Finals: e160 fork (59451947) and e159 fork (59469607); net35 is no longer a pick.
  Both scored, so their private scores are fixed and no runtime risk remains. They share the e160 lineage, so the pair hedges only the
  public-tuned AS355 knobs, not the method.
- 2026-12-07: owner marked the final picks on the Submissions page: e160 fork 59451947 and e159 fork 59469607.
- 2026-12-07: owner chose the "weak rank-1 fork" route (CLAUDE.md): one modified e160 fork changing only the weak group's rank 1
  by collision-energy-matched merged library matching (the idea of Rishabh Bafna's public v11 MergedLib, read as text; its saved
  notebook has no outputs, so its in-run validation is not visible). Checked first on held-out np-examples
  (`scripts/experiments/merged_lib_probe.py`, MEASURED, 250 queries, our cosine; per candidate and adduct, library spectra whose
  energies lie inside the query's range +-10 eV are merged on a 0.01 Da grid, else all of them; promotion when the merged top 1
  differs from the single-spectrum leader, scores >= threshold and beats the leader's merged score by 0.10;
  `runs/merged_lib_probe*.log`):
  - class 1 (own np-examples spectra hidden): 23 weak; single-spectrum top 1 right for 20, merged top 1 right for 14. Promotions at
    thresholds 0.50 / 0.60 / 0.70: 3 / 2 / 1, right 0 / 0 / 0, displacing a right leader 2 / 1 / 1; none at >= 0.75.
  - class 2 (all spectra of the answer hidden): 84 weak; promotions at 0.50 / 0.60: 5 / 2, all wrong (in e160 they would displace
    a rank 1 from another channel); none at >= 0.70.
  Verdict: FALSIFIED, no fork pushed, no GPU or submission spent. Merged matching is worse than single-spectrum matching here, and
  the class-1 weak ceiling is 3 molecules of 250. A v11-style calibration (precision >= 0.80) would find no threshold and leave
  e160 unchanged, so the fork would rescore 0.526. INFERRED limit: v11 adds a neutral-loss cosine, not measured here.
- 2026-12-08: board moved (MEASURED, leaderboard download 09:45 UTC, 7,110 teams): our 0.526 now ranks 1,162 (375 on 2026-12-07).
  644 teams sit at exactly 0.531 (ranks 139-782), 242 at 0.527, 170 at 0.526; top 0.578; medal lines about gold 24, silver 355,
  bronze 711. Source: sanpier's public "Neural Rank-1 Swap" (verified 0.531) = e160 + analog TOP_NEIGHBOURS 8 -> 12 (+0.001 public)
  + one last cell: on lists ICEBERG/GLACIER could not score (mostly negative mode), a same-formula candidate that V10, V9, CrossPhys
  and V11 all rate above the leader takes rank 1 and the leader drops to rank 2; library-matched lists (>= 0.825) skipped, at most
  15 molecules (+0.004 public). Read as text: mizeroluckygall's and ozertuu's notebooks are the same code (one final-check cell
  differs); banany338's latest version runs sanpier's code unchanged (0.531); evgendvorkin's is an EDA in front of the public
  pipeline (claims 0.531). Owner chose to fork sanpier unchanged (build/s531, private) and swap it in for e159 if it scores 0.531:
  the picks then cover both private outcomes of the swap (e160 without it, s531 with it). A late copy sits at the bottom of the
  0.531 tie block on both boards.
- 2026-12-08: shared FPNet, read as text (agent report; dmitriigluzdov/casmi26-fold-safe-fpnet, ahmedberatozer/casmi26-v3-models and
  v2-pool; files in the ignored refs/public/fpnet_research/). Bits: 10,226 columns of a 16,551-bit binary concatenation (ECFP4 4096,
  ECFP6 4096, FCFP4 2048, RDKit path 6 2048, atom pair 2048, torsion 2048, MACCS 167) kept at pool frequency 0.005-0.995; RDKit
  from SMILES only. Model: peak transformer d 512, 8 layers, 8 heads, sinusoidal m/z and neutral-loss embeddings, global token
  (precursor, CE, adduct, polarity, merged count), CLS + mean -> 2048 -> 10,226 logits, element aux head; 49.7M parameters.
  Training: in-window rank CE over 64 candidates (63 random negatives within +-10 ppm) + BCE + 0.1 element loss, AdamW 3e-4, batch
  256, 82,855 steps (5.0 h, 4.6 it/s, GPU not named), merge/peak-dropout/jitter augmentation. Protocol (3,000 held-out groups,
  499 NP; truth always in window, median 87-95 / 54 candidates): fold hold top1 0.669-0.692 (MRR@25 0.784-0.801), NP top1
  0.307-0.357 (MRR 0.488-0.517); fold-0 hold top1 still rising at the end (0.549 at 5k, 0.648 at 25k, 0.676 at 83k steps).
  e160 averages logits over a ModelBank of checkpoints (UNIQ runner loads every fpnet_*.pt) and mixes single and merged
  spectra; its PubChem/VT consumers are compressed payloads not decoded. A drop-in member needs the same class, bit order and
  logit scale. Cost here (INFERRED): 1-2 days per model on the shared M3 Max, or ~2 Kaggle T4 sessions per fine-tune; the
  pool (710,701 structures) fingerprints must be rebuilt, and the training code reimplemented (downloaded code is never run).
- 2026-12-08: owner decision: fingerprint-model attempt stopped after the FPNet cost estimate (3-4 of 6 days, 2+ T4 sessions, LB record 0 of 7 for retrains). Finals: e160 fork + s531 fork once it scores 0.531.
- 2026-12-08: s531 fork v1 commit run (T4, MEASURED from the log): pushed 08:44 UTC, COMPLETE by ~09:30; final check rows 400
  (analog rows 308), STRAT weak 270 (changed 0 in the commit run), neural swap dry run "would fire 0". The output and first log
  fetches came back empty, and the log fallback missed this lineage's wording ("molecules 400", final "'rows': 400"), so
  `push_fork.sh` stopped; submitted by hand as 59538380 at 09:34 UTC (pending). The fallback now matches both wordings.
- 2026-12-08: fingerprint-model training, owner go (cap USD 100, GCP project of a secondary Kaggle account). GCP: data prep on a CPU VM
  (MEASURED): the kit's spectrum cache built from train.parquet and `make_split.py` fold 0 reproduce the published fold-0 split
  exactly (55,367 structures: hold 55,102, np 265, same sids). The project-wide GPU quota request (1) was DENIED (new billing
  account), so the VM and disk were deleted (spend under USD 1) and, on the owner's choice, the run moved to a private Kaggle
  T4 notebook (`muhakabartay/casmi26-fpnet-ft`, staged in the ignored build/fpnet_kaggle; kit patched in build/fpnet_gcp:
  `--init` fine-tune, `--full_window` negatives = every other structure of the +-10 ppm window up to K=191, padding masked,
  per-group ranks saved). Order inside the run: rebuild cache and split, reproduce the shared fold-0 model with eval_ckpt
  (must match hold 0.676 / np 0.329 within 0.02, else no training), fine-tune from fold 0 (lr 1e-4, warmup 500, ~9.5 h budget,
  eval every 5k steps), then a paired bootstrap of top-1 and MRR@25 against the fold-0 model on the same groups (`gate.json`).
  Pushed 10:33 UTC.
- 2026-12-08: s531 fork submission 59538380 scored public 0.531 (MEASURED, seen 17:30 UTC; e160 fork and e159 0.526). It meets
  the owner's swap rule: pick 2 moves from e159 to s531, so the finals are e160 fork (0.526, no neural swap) + s531 fork (0.531,
  with the swap). The owner marks the change on Kaggle.
- 2026-12-08: FPNet fine-tune result (MEASURED, Kaggle T4, 10:33-17:38 UTC, 40,000 steps, stopped at max_steps). The shared
  fold-0 model reproduced on its own protocol (hold top1 0.6763 / MRR@25 0.7898, np top1 0.3287 / MRR 0.5058, n 3,000 / 499).
  Full-window negatives (K 191, lr 1e-4) did not move it: across the 8 checkpoints (5k-40k) hold top1 0.668-0.679 and np top1
  0.311-0.333. Best np top1 was +0.004 at 10k (paired bootstrap CI -0.022 to +0.030) with hold -0.008; final -0.014 np top1.
  No checkpoint has an np gain with CI above zero, so the gate FAILS and no ModelBank fork is built. Reading: the window-negative
  objective was not the limit of the shared model; a gain would need new data or a different model, not more of the same
  training. Spend: Kaggle T4 quota only; GCP under USD 1 of the USD 100 cap. Outputs in ignored runs/fpnet-ft/.
- 2026-12-08: owner switched pick 2 to the s531 fork on Kaggle; finals marked: e160 fork + s531 fork.
- 2026-12-08: owner go for blend 1 (tie-break variant of s531). Reason: all 644 public-0.531 teams submit the same
  predictions, so they tie on private too and a late copy sits at the bottom of the block; a variant that lands above the
  block on private passes all of them. Blend 1 = weight soup (0.5/0.5) of the shared fold-0 FPNet and our fine-tune, replacing
  fold-0 in the three places s531 loads it (UNIQ fingerprint stage, VT runner, analog channel; staged in ignored
  build/s531soup, kernel `muhakabartay/casmi26-s531-soup`; our checkpoint in private dataset `muhakabartay/casmi26-fpnet-ft-ckpt`).
  The Kaggle push of a soup check was refused: weekly GPU quota of 30 h used up. The check (baseline repro, then soup, logit
  ensemble and fine-tune alone against fold-0 on the same groups) runs as a CPU kernel (`muhakabartay/casmi26-fpnet-soup`,
  eval_ckpt made device-aware); the s531 soup fork needs a T4 and waits for the quota reset.
- 2026-12-09: soup check COMPLETE (Kaggle CPU, 2,982 s, MEASURED; outputs in ignored runs/fpnet-soup). Baseline fold-0 reproduced
  (hold n 3,000 top1 0.676 / MRR@25 0.7897; NP n 499 top1 0.3287 / MRR@25 0.5059). Paired bootstrap against fold-0, delta with 95% CI:
  soup hold top1 +0.000 (-0.007, +0.007), MRR +0.0013 (-0.0023, +0.0049); NP top1 +0.000 (-0.018, +0.018), MRR +0.0003 (-0.0094, +0.0103).
  Logit ensemble hold top1 +0.000, MRR +0.0010; NP top1 +0.002 (-0.016, +0.020), MRR +0.0017 (-0.0082, +0.0116).
  Fine-tune alone hold top1 -0.004 (-0.013, +0.006); NP top1 -0.016 (-0.040, +0.008), MRR -0.011.
  Verdict: the soup is not worse than fold-0 (neutral within noise), so it is fit for its purpose as a tie-break variant, not an
  improvement. Owner asked for GCP on 2026-12-09: not possible, a code-competition submission scores only as a Kaggle notebook on the
  hidden test; a Kaggle CPU fork is ruled out because s531's neural scoring asserts a GPU. The T4 fork waits for the quota reset
  (owner: 72 h, about 2026-12-11 23:45 UTC), which still leaves about 2 days before the deadline.
- 2026-12-10: blend 2 dropped before building: mizeroluckygall's six-model fusion has the same code as our s531 fork except the
  final-check cell (sha256 per code cell, MEASURED), so a rank fusion of the two would rewrite s531. In its place two one-constant
  variants of s531 are staged (ignored build/s531q10, build/s531nb16; kernels muhakabartay/casmi26-s531-q10, -nb16, T4, private):
  one inserted cell edits analog_core.py after the cell that writes it and before the analog cell copies and imports it
  (checked once against the decoded payload). q10: MAX_QUERY_SPECTRA 6 -> 10 (davutkursun's public v15 on the 0.527 base, score
  pending; only molecules with more than 6 spectra change; v11 commit run spent 420 s of the channel's 2,700 s cap). nb16:
  TOP_NEIGHBOURS 12 -> 16 (davutkursun's v13, score pending; 8 -> 12 measured +0.001 on three bases by yunlong). Neither is
  measured on held-out data: they are lottery tickets with a one-step-up rationale, picked only if public >= 0.532.
  Owner asked 2026-12-10 whether results can be computed locally or on GCP and uploaded: no, see COMPETITION.md (notebook only).
- 2026-12-10: owner go: push q10 and nb16 after blend 1 at the GPU reset and submit each once. Queued as background jobs on the Mac:
  blend 1 from 2026-12-11 23:50 UTC; q10 and nb16 start once the soup kernel exists, retrying while GPU sessions are full or
  the quota refuses, until 2026-12-14 12:00 UTC.
- 2026-12-10: owner shared cosmorin's public notebook "How to Reach Silver: CASMI26 0.532 Reproduction" (read as text only).
  Its code is our s531 fork plus one inserted cell before the last (MEASURED, code cells compared one by one): a ranks 2-25 rerank
  that fuses 8 of cosmorin's own models (public dataset cosmorin/casmi26-neon-3neural-scorers) with the cached e160 V10/V9/CP/V11
  scores (Z-RRF, library shield lib < 0.80, KEEP1, so rank 1 never moves); in the scoring rerun it is fail-closed (keeps the s531
  file on error) and skips if less than 300 s of an 8.75 h budget remain. Its notes cite submission 59614013, public 0.532 (about
  rank 300 on 2026-12-09), not verified by us. Owner go: replace the queued s531 soup/q10/nb16 pushes with four c532 forks
  (ignored build/c532{fork,soup,nb16,q10}, kernels muhakabartay/casmi26-c532-*, T4, private), each submitted once after the GPU
  reset: fork = cosmorin unchanged (code cells identical, MEASURED); soup, nb16, q10 = the earlier s531 variants with the rerank
  cell stacked (the edited cells do not overlap). Picks: the c532 fork replaces the e160 pick if it scores >= 0.532; pick 2 is a
  variant scoring above the fork, else s531. The old jobs were stopped before pushing anything.
- 2026-12-10 19:24 UTC: two new top public notebooks, read as text: banany338 "0.532 explained" has code identical to our c532 fork;
  mizeroluckygall's "twelve-model rank 2-25 fusion" differs only in the final-check cell's printout. Same datasets and kernel
  sources as cosmorin's (MEASURED). Nothing to add to the queue.
- 2026-12-12 ~23:59-01:55 UTC: c532 queue ran after the GPU reset. fork: first push hit the quota at 23:59, pushed 00:49 (2 GPU
  sessions max), commit run COMPLETE. nb16 v1: commit run COMPLETE (run log: 'rows': 400, nb16 edit applied, rerank self-test passed, all 8 models
  on cuda, r1_moved 0); push_fork reported 0 rows only because the run-log download came back empty; submitted by hand 01:37 UTC.
  soup v1: commit run ERROR, NameError 'vt' in the VT runner (cell 31 payload): my blend-1 edit put the comment marker before
  `vt = ...` on the same line, so vt was never assigned. Fixed in build/c532soup and build/s531soup (payload re-packed, sha256
  updated, compiles), soup v2 pushed. Lesson: compile-checking a payload does not catch a dropped assignment; diff edited
  payloads line by line before pushing.
- 2026-12-12 01:55 UTC: fork and q10 commit runs COMPLETE, both flagged "0 rows" by push_fork for the same empty-log reason.
  Logs fetched by hand: 'rows': 400, all 8 rerank models ok on cuda, r1_moved 0, no tracebacks; q10 edit applied. Submitted both.
  The fork, nb16 and q10 commit outputs share one sha256 (the 12 visible molecules do not reach the edited analog settings).
  push_fork.sh: the run-log fallback must retry an empty download instead of reading it as 0 rows (fix after soup v2 finishes,
  since a running copy reads the script).
- 2026-12-12 02:20 UTC: owner go for two more forks. (1) c532 mh = dankuomu's public "iter17mh4mass" unchanged except c532's
  kernel inputs (it dropped popwenman's kernel output; kept so the only change is its two cells): [M+H]+ PubChem return
  (2 missing PubChem-channel candidates at rank 4 for [M+H]+-only molecules, no evidence published) and a MASS-TOP8
  partition without the rank-1 swap. Last submission of 2026-12-12. (2) c532 mt8 = c532 + hewulayu's MASS-TOP8 cell verbatim
  (casmi26-mass-top8-lead cell 20) before the final check: stable partition of ranks 2-8 by the timsTOF mass band (centre
  -1.5 ppm, band 7) plus arm B2, a gated rank-1 swap (leader out of band, neutral mass anchored by >= 2 spectra within
  5 ppm, library_max < 0.9 from frozen_candidate_evidence.parquet, swap with a rank 2-4 candidate within 3 ppm). Author
  holdout +0.0049 on 400 cross-library molecules with B2, +0.0015 without; cosmorin measured +0.0011 CI [0, +0.0028] for
  the partition (claims, not ours). c532 already has the v8 mass prior (MASS_W 0.15) and E180X, not MASS-TOP8 (MEASURED).
  Submitted after 00:05 UTC on 2026-12-13 (push_fork.sh SUBMIT_NOT_BEFORE). Pick rule: mt8 is pick 2 if it scores >= the
  c532 fork, since it carries the most holdout evidence. GPU sessions are shared with other projects on the account (2 max).
  Community findings collected in docs/COMMUNITY_NOTES.md.
- 2026-12-12 02:48 UTC: soup v2 commit run COMPLETE (log: 'rows': 400, soup built, rerank self-test ok, no tracebacks); the old push_fork copy read an empty log as 0 rows; submitted by hand.
- 2026-12-12 04:56 UTC: c532 mh v1 pushed 03:43 UTC (after nine 2-session retries), commit run passed push_fork's row check,
  submitted (ref 59733433); all 5 of 2026-12-12 used. c532 mt8 v1 pushed 02:47 UTC, waits to submit after 00:05 UTC 2026-12-13.
  Scores for nb16, fork, q10, soup v2 and mh still PENDING.
- 2026-12-12 15:43 UTC: all five c532 submissions scored public 0.532 (nb16 59727112, fork 59727600, q10 59727602,
  soup v2 59729326, mh 59733433). The fork reproduces cosmorin's 0.532 and replaces the e160 pick (picks: c532 fork + s531 fork).
  No variant separates from the fork at 3 decimals on ~124 public molecules, so none earns pick 2 on the stated rule; the
  analog-setting edits (nb16, q10), the weight soup and dankuomu's [M+H]+ return plus partition are each worth < 0.0005
  public, or cancel. Pick 2 waits for mt8 (submits after 00:05 UTC 2026-12-13).
- 2026-12-12 16:10 UTC: owner selected the c532 fork and c532 mh as final picks (mt8 replaces mh if it scores >= 0.532).
  Owner go for c532 stack (build/c532stack, muhakabartay/casmi26-c532-stack): c532 mt8 plus dankuomu's [M+H]+ PubChem return
  cell verbatim, placed AFTER MASS-TOP8 so the B2 rank-1 swap sees the lists it was measured on and the return only touches
  ranks 4-25; mh's own partition cell is left out (MASS-TOP8 already partitions ranks 2-8). No output-file collisions.
  Submits after 00:15 UTC 2026-12-13, after mt8. An ensemble of the 0.532 variants was rejected: they share rank 1 by
  construction, so averaging returns the same lists; a newly trained small model was rejected for lack of labelled
  full-pipeline lists and time.
- 2026-12-13 00:07 UTC: c532 mt8 v1 submitted (ref 59778989), commit run 'rows': 400, no tracebacks. c532 stack v1 pushed
  2026-12-12 15:45 UTC, submits after 00:15 UTC. Proposed to the owner, not yet approved: stack + published-example exclusion
  (demote the 250 enveda-np-examples structures, rank 1 included; rule INFERRED from cosmorin's ledger, holdout +0.0033
  CI [0, +0.0083]).
- 2026-12-13 00:15 UTC: c532 stack v1 submitted (ref 59779453); 3 submissions left today.
- 2026-12-13 UTC: owner go for c532 npx (build/c532npx, muhakabartay/casmi26-c532-npx) = c532 stack + our published-example
  exclusion cell after the PubChem return: candidates whose metric key (no stereo, canonical tautomer, InChIKey block 1) is
  one of the 250 enveda-np-examples structures move to the end of their list, rank 1 included, order otherwise kept, nothing
  dropped, fail-closed on the rerun. Local check (MEASURED): 251 SMILES give 250 keys. Rule INFERRED from cosmorin's ledger
  (holdout +0.0033, CI [0, +0.0083]); risk: a hidden molecule that is one of the 250 is lost. Submits when its commit run passes.
- 2026-12-13 05:06 UTC: c532 npx v1 submitted (ref 59789183); 2 submissions left today. Commit-run audit: example_keys 250, rows 400, changed 0, rank1_moved 0, 9.5 s (the visible molecules carry no example structures, so the commit run proves only that the cell runs).
- 2026-12-13 15:05 UTC: scores (public). c532 npx 0.535 (59789183), c532 stack 0.532 (59779453), c532 mt8 0.532 (59778989).
  MASS-TOP8 with the B2 rank-1 swap and the [M+H]+ PubChem return do not show on public; the published-example exclusion
  (rank 1 included) adds +0.003, about one molecule moved to rank 1 on ~124 public molecules (within the 0.016 noise of a
  single comparison, but the only variant of nine c532-family submissions to leave the 0.532 block). Advice: picks c532 npx
  (0.535) + c532 fork (0.532) as the hedge that carries neither the exclusion nor MASS-TOP8.
- 2026-12-13 15:40 UTC: LB check (MEASURED, 7,327 teams): 259 teams above 0.535, 105 at 0.535; 0.532 block 1,152 teams.
  Owner chose picks c532 npx + c532 fork advice; blend of 0.532 and 0.535 rejected (npx = stack + exclusion, so a rank
  blend would only pull the excluded structures back up). Owner go for c532 npr (build/c532npr, muhakabartay/casmi26-c532-npr):
  npx with the exclusion cell replaced by drop-and-refill: example structures dropped (rank 1 included), every list refilled
  to 25 from earlier stage snapshots (submission_pre_*.csv, most recent first) then the e004 PubChem channel, never repeating a
  metric key or adding an example; refills only append, so no kept candidate changes rank. Expected public: 0.535 (tail only).
- 2026-12-13 21:48 UTC: c532 npr v1 submitted after ~6.5 h in Kaggle's T4 x2 queue (no own kernel running); 1 submission left today. Commit-run audit: example_keys 250, refill sources 16, dropped 0, refilled 0 (visible lists already full at 25 and carry no example structures), 9.6 s.
- 2026-12-14 10:08 UTC: c532 npr scored public 0.535 (59829604), same as npx: drop-and-refill adds nothing visible over demotion. Final picks advice unchanged: c532 npx (0.535) + c532 fork (0.532); npx kept over npr because its change is smaller (no refill from earlier stages).
- 2026-12-14 UTC: final picks: c532 npx (0.535) + c532 fork (0.532). npx and npr both report 0.535 at the precision Kaggle gives (3 decimals); npx kept, as the leaderboard counts it as the earlier 0.535 and its change is the smaller one. Not both 0.535s: they differ only in list tails, so the fork is the only real hedge against the exclusion failing on private.
- 2026-12-14 UTC: owner marked the finals on Kaggle: c532 npx + c532 fork. Entry done unless the owner says go.
- 2026-12-14 11:35 UTC: last idea checked (MEASURED): could the 400 visible test molecules be a second 'published, so not hidden' set like the np-examples? Every one of the 1,213 visible spectra matches an enveda-180 train spectrum by precursor m/z (1,019 enveda-180 only), so the visible copy is the synthetic library, which c532's E180X already demotes. No new exclusion set; no further submissions.
- 2026-12-15 UTC: competition closed. Private rank 922 (owner). Private scores (MEASURED): c532 npx 0.372 and c532 npr 0.372 (best of all our submissions), c532 fork and all other c532 variants 0.370, s531 fork 0.364, e159/e160 forks 0.363/0.362, best own pipeline v7 c300np 0.267. Picks c532 npx + c532 fork were the right two: npx was our top private score. The published-example exclusion held on private (+0.002 over the c532 block); MASS-TOP8, the [M+H]+ return, analog neighbours, analog queries and the FPNet soup changed nothing on private either. Public-to-private drop ~0.16 for every fork, so the public ranking of forks was preserved.
