## Why

The documentation-ranked PubChem tier lost 0.060 on the LB (0.229 against 0.289) when the shipped ranker met its
candidates untrained, and retrained it gained only +0.0036 offline (CI spans zero). Documentation favours studied
compounds, which the hidden test mostly is not. The A5 fingerprint model orders structures by the spectrum instead.
On 250 held-out np-examples (`scripts/experiments/tier_fp_probe.py`, MEASURED 2026-12-04) the tier's 7 ppm window
holds about 5,400 structures (median) and the answer for 96.8%; the documentation top 100 holds it for 84.0%, and
adding the fingerprint's top 100 outside it raises that to 90.0%, every fold gaining (+3.6 to +10.0 points). The sum
of both z-scores beats documentation alone at every depth (top 1 46.4% against 42.0%). Scoring a window costs 0.5 s
per molecule.

## What Changes

- Port `StructureScorer` (`scores(query, smiles) -> list[float]`); `FingerprintSelector` implements it with the A5 model.
- `TierGenerator` with a scorer and `fp_top_n` > 0 also proposes the fingerprint's best `fp_top_n` window rows outside
  the documentation shortlist; every tier candidate then carries `fp_ll`, `tier_fp_rank` and `tier_doc_rank`.
- `--tier-fp-top-n N` (with `--tier` and a fingerprint model; fold models in `evaluate`, the full model in `predict`).
- `--rank-depth N`: candidates kept before the ranker, and the depth of fragment and fingerprint scoring (today 200,
  100 and 200), so that the added candidates reach the ranker with every feature.
- `scripts/experiments/fp_tier_ranker.sh`: dumps with the new candidates, a ranker trained on them, compared against
  mix-fp2-noprior.

## Non-goals

The dataset's precomputed fingerprints; a new fingerprint model; forward simulation; any finishing step.

## Falsified by

If the retrained ranker loses class 1 (class1 dump MRR below 0.9063), or if its LB arm does not beat net35's 0.291,
the fingerprint-selected tier is not adopted. np-examples cannot measure class-3 gains (its answers are in our pool),
so the offline mix only has to show no loss; the LB decides the gain.

## Cost

Local dumps, longer than the tier's 8.6 s per molecule because of fragment scoring at the greater depth (measured
before the full run); one Kaggle CPU slot for about 2 h per arm; at most three arms, each owner-approved.
