## Why

Our learned ranker decides every rank, rank 1 included. Public pipelines lose 0.02 to 0.05 on the LB whenever a prior or
neural score reaches rank 1, and gain when the same signals reorder ranks 2-25 only (documentation prior +0.010,
external-library overlay at cosine 0.80 +0.006, in-test network at lambda 0.35 +0.004; authors' LB runs, noise about
0.004). Our own LB history agrees: fame features inside the rank-1-deciding ranker cost 0.070 (v3 against v4). The
offline check cannot judge class-2 effects (2026-11-18), so the LB has to, and one Kaggle run costs about 90 min of a
CPU slot that is shared with other projects.

## What Changes

- `casmi.application.finishing`: a tail prior that keeps rank 1 and reorders the next candidates by z(score) + w x a
  candidate feature; a `Variant` (leader pin at cosine tau, tail prior, network lambda) parsed from
  `name[:tau=X][:tail=W][:feat=F][:lam=L]`.
- `predict --variant SPEC` (repeatable) writes `OUT_<name>.csv` beside the main submission from the same candidate
  lists, so one Kaggle run yields several submissions (`kaggle competitions submit -k ... -f submission_<name>.csv`).
  The main file is unchanged.
- The submission notebook writes the variants; the owner picks which files to submit.

## Non-goals

New candidate sources (the PubChem tier is its own change); retraining the ranker.

## Falsified by

If neither the leader pin nor the tail prior moves the public LB by more than 0.004 in either direction, rank-1
protection is not where our gap is, and the effort goes to candidate recall.

## Cost

One local run on the visible test (mechanics only), one Kaggle run (about 90 min), and one submission per variant the
owner chooses to score.
