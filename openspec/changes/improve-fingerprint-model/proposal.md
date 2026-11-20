## Why

Six LB submissions show the offline check rewards any feature that marks a known natural product, while the hidden
test punishes it, so the prior is exhausted as a lever (best public LB 0.290, v5). The public pipelines gain +0.03 to
+0.07 on the LB (0.266 -> 0.300-0.336) from a spectrum-to-fingerprint network that scores the candidate list. A
fingerprint score reads only the spectrum and the candidate's structure, nothing about how studied a compound is,
so its offline gains should transfer. Our A5 model is weak: trained 20 epochs on CPU with the loss still falling, it
ranks the answer among the pool candidates of the disjoint queries at MRR 0.366 by itself (analogues 0.548 on the
zero-spectra candidates).

## What Changes

- A fame-free offline measure: MRR of the answer among pool candidates ordered by the fingerprint score alone, on
  the disjoint np-examples dump (`scripts/experiments/fp_only_mrr.py`).
- Stronger A5 models, CPU only: more epochs, wider layers, and the choice of training spectra, each compared on
  that measure.
- The best model enters the pipeline as a weighted score on the final list (the public fusion) or as the ranker's
  feature, decided offline on class 1 (must not lose) and then on the LB.

## Non-goals

Kaggle GPU (fintfm's quota); forward spectrum simulation; new candidate databases; more prior ablations.

## Falsified by

If three times the epochs and twice the width raise the fingerprint-only MRR by less than 0.03, model capacity and
training time are not the limit: stop and record.

## Cost

Local training in numpy: about 40 s per epoch per model on 4 cores (Kaggle measurement); a 60-epoch fold-specific
set of six models is about 4 h of CPU, run under memory-pressure checks beside the shared pipeline, or as a Kaggle
CPU kernel when a slot is free. One LB submission per finished candidate, each with the owner's approval.
