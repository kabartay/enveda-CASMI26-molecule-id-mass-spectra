# Community notes (for the write-up)

Summaries in our own words of public discussion posts and notebooks read in the final week. Their numbers are the
authors' claims, not our measurements, unless marked MEASURED. No third-party code is kept here.

## Noise floor of the public leaderboard

- The public split is about 31% of the 400 test molecules (about 124 to 130 molecules); 69% of the final score is private.
- One molecule moving from rank 2 to rank 1 is worth about +0.004 public MRR@25 (+0.0076 for a miss turned into a rank-1
  hit); rank 3 to 2 about +0.0013. The standard error of the difference between two submissions is about 0.016
  (Udam Liyanage, "Lessons from ~30 submissions").
- Scores quantise into tie blocks: 0.511 held by about 550 teams, 0.531 by about 1,118. cosmorin submitted eight
  plausible variants of the 0.531 stack (GLACIER pos/neg layers, arm variants, a DreaMS swap, a canonicalisation fix):
  all scored exactly 0.531 (cosmorin, "Claimed vs Reproduced Scores, Verified").
- Rule of thumb from Udam Liyanage: offline gains below about 0.03 (end-to-end MRR on full lists) were invisible on the
  public board. A panel gain shrinks twice before it reaches the board: dilution (only the isomer-limited share of
  molecules can move, about a third) and overlap with signal the pipeline already carries.
- Selection rule cosmorin adopted: ask "can it lose?" rather than "did it gain?"; prefer changes whose worst case is zero
  by construction (rank 1 frozen, guarded, fail-closed write).

## Reproduction is not guaranteed

- Byte-identical copies of the alexchilton / ozertuu lineage reproduced to the third decimal (0.467 to 0.531).
- adityaraj0612's exp495 Super-DreaMS (author team 0.532) scored 0.430 for cosmorin on an md5-identical file: the hidden
  rerun diverged inside pretrained-embedding candidate channels.
- Kernel titles are not scores: guiwuer "kz535/kz550" and swx7ppj "541" belong to teams at 0.531 in the LB CSV. Check
  the team score and that the kernel's last run sits just before the submission.

## Where the errors are

- When the truth is in the list but not first, the wrong winner has the same molecular formula about 98% of the time.
  Separating constitutional isomers is the lever; mass windows and formula scoring are not.
- On timsTOF, 99% of precursors are within about 5 ppm; widening 8.5 to 10 ppm barely changes candidate counts.
- About 8% of holdout molecules had a tautomer copy of the truth under another PubChem key: deduplicate on the metric
  key (InChIKey-14 after RDKit tautomer canonicalisation). c532's final layer already does (MEASURED: dedup in the
  public stack's final layer).
- Curated NP databases (ChEBI, LIPID MAPS, NPAtlas) added no coverage beyond PubChem plus COCONUT; membership flags
  looked good on public holdouts and hurt on the board.
- Deleting the truth from the database to simulate novel molecules overstated a derivative generator's reach about 3x.
- In-silico fragmentation (NeckBeard's MetFrag-lite ablation, 241 np-examples, then four held-out panels): parsimony
  helps (down-weight 2-bond cleavages, linear intensity, 0.005 Da, H shifts -2..+3); hand-written bond-propensity rules
  and 3-bond cleavages do not. Tuning on the reported panel inflated the gain 2.8x (+0.065 to +0.023 held out), and the
  +0.023 was invisible on the board, as the 0.03 rule predicts.
- Isotopes: M+1/M0 in MS2 recovers carbon count to about +-25% for about 41% of molecules; worth +0.011, dropped.

## Local validation is mostly leakage

- mohammedhasanabdulla's validation kit runs unmodified public notebooks on the 250 enveda-np-examples with train masked:
  MRR@25 0.887 (207/250 top-1) for a pipeline that scores 0.514 on the board. The examples remain in GNPS/MassBank
  libraries, PubChem popularity priors and candidate tables. Useful for crash tests and coarse A/B, not for levels.
- cosmorin's answer: rebuild a public notebook byte-identically, require it to land on its published score, then measure
  only the component under test on a holdout built from the frozen pipeline's own outputs.

## Mechanisms above the 0.531 stack

| Mechanism | Source | Evidence |
|---|---|---|
| Ranks 2-25 12-architecture fusion, KEEP1, library shield 0.80, fail-closed | cosmorin (neon17, dataset casmi26-neon-3neural-scorers) | public 0.531 to 0.532 (ref 59614013) |
| MASS-TOP8: stable partition of ranks 2-8 by mass band (centre -1.5 ppm, band 7) | hewulayu (team 0.539) | author holdout +0.0015 (xlib 400), +0.0018 (same-lib 750); cosmorin holdout +0.0011, CI [0, +0.0028] |
| MASS-TOP8 arm B2: gated rank-1 swap (leader out of band, neutral mass anchored, library < 0.9, swap with a rank 2-4 candidate within 3 ppm) | hewulayu | author holdout +0.0049 on xlib (15 swaps) |
| [M+H]+ PubChem return: 2 missing PubChem-channel candidates inserted at rank 4 | dankuomu | none published |
| Published-example exclusion | abhishekgodara (0.535 disclosure), measured by cosmorin | ranks 2-25: +0.0000; incl. rank 1: +0.0033, CI [0, +0.0083] |

## Compliance context (for the final disclosure)

- A finalist's disclosure lists the external inputs of the public stack: MassBank harmonized, GNPS ExtLib with the 117
  GNPS-NIST14-MATCHES rows removed at runtime, ICEBERG/GLACIER (permitted, discussion 761105), DreaMS fine-tunes (base
  checkpoint allowed, 760397), LOTUS/NPAtlas/COCONUT/PubChem via datasets. No NIST, METLIN, mzCloud or Wiley.
- The V66AG analog channel's analog_ranker3.txt is awaiting a host ruling (thread 765989). Every 0.53 stack, ours
  included, uses it.

## Our findings this week (MEASURED unless marked)

- A fork's commit run sees only the 12 visible molecules: the c532 fork, nb16 and q10 commit outputs were byte-identical
  (one sha256), so a commit run proves a variant runs, never that it changes anything.
- `kaggle kernels output` on a stack that writes hundreds of files hits rate limits; `kaggle kernels logs` can come back
  empty. push_fork.sh read an empty log as "0 rows" three times on 2026-12-12; it now retries the log download.
- Stacking changes onto a public notebook works cell by cell when the edited cells do not overlap (c532 + soup, nb16, q10
  all built mechanically). Edits inside lzma/b85 payloads need a line-by-line diff of the decoded body: a comment marker
  placed before `vt = ...` on the same line compiled cleanly and failed only on Kaggle (soup v1, NameError).
- Kaggle allows 2 concurrent GPU batch sessions per account; a third push fails with "Maximum batch GPU session count".
- FPNet weight soup (fold-0 + our fine-tune, 0.5/0.5): neutral against fold-0 on hold and NP groups (DESIGN 2026-12-09).
- Ten c532-family submissions (2026-12-12 to 14): every ranks 2-25 change scored 0.532 (analog neighbours 16, query spectra
  10, FPNet soup, [M+H]+ PubChem return, MASS-TOP8 with and without its gated rank-1 swap). Only the published-example
  exclusion with rank 1 included left the block: 0.535, as demotion (npx) and as drop-and-refill (npr). It agrees with
  cosmorin's holdout (+0.0033, CI [0, +0.0083]) and confirms the noise-floor rule: the public board moves on rank 1 only.
  Our implementation: metric key (no stereo, canonical tautomer, InChIKey block 1) of the 250 enveda-np-examples
  structures, matching candidates moved to the end of each list (the rule itself is INFERRED from the ledger summary).
- Kaggle's T4 x2 pool queued a commit run for 6.5 h on 2026-12-13 with no other kernel of ours running.
- Final picks: c532 npx (0.535) + c532 fork (0.532) as the hedge against the exclusion failing on private.
- Private result (2026-12-15): rank 922. c532 npx and npr 0.372, every other c532 variant 0.370, s531 fork 0.364.
  The exclusion held on private (+0.002); the public order of forks was preserved (every fork dropped ~0.16).

## Ideas not tried (for later; no write-up planned)

- Same-formula isomer panel as the development metric (truth plus top-ranked same-formula rivals), checked on several
  panels from different libraries before believing a gain.
- Fragmentation parsimony features (cleavage count, 2-bond down-weighting) as ranker inputs; NeckBeard's held-out +0.023
  on panels suggests a real but small signal.
- An honest local CV: remove validation molecules from every external library, prior and candidate table, not only train;
  or cosmorin's route, a holdout built from a frozen pipeline's own outputs varying one component.
- MASS-TOP8 arm B2 with our own gate check: how often the leader is out of band on np-examples lists from our pipeline.
- Multi-seed averaging for any trained ranker before comparing arms (seed noise up to +-0.007 holdout MRR reported).
- For final picks under a 69% private split: pair the best public score with the variant that has the most holdout
  evidence, not two public-score ties.
