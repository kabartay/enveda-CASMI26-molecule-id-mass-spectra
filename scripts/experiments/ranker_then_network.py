"""A6 then A10 offline: leave-one-fold-out LightGBM scores, then the in-batch network rerank.

The network rerank needs the queries' spectra (for links) and each candidate's SMILES (for Tanimoto), so it
cannot run inside ``train-ranker``. This script rebuilds the np-examples hold-out queries, scores a feature
dump (with a ``smiles`` column, written by ``evaluate --dump-features``) with ``cross_fold``, reranks every
subset's lists with ``network.rerank`` (each subset prefix, e.g. ``c1:`` or ``d:``, is its own batch, as the
test file is at prediction) and writes two run files for ``casmi compare``: NAME-a6.json and NAME.json.

Usage:
    scripts/experiments/ranker_then_network.py --dump runs/dump-mix.parquet --run runs/mix.json --name mix-a6-a10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.adapters import learned_ranker, network
from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.application.evaluate import build_holdout
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.candidates import MAX_RANK, Candidate
from casmi.interfaces.cli import MAX_ABS_PPM, MIN_BASE_PEAK, data_dir, load_structures


def ranked_lists(scored: pl.DataFrame) -> dict[str, list[tuple[Candidate, bool]]]:
    """Each molecule's candidates ordered by ``learned`` (best first), with their labels."""
    out: dict[str, list[tuple[Candidate, bool]]] = {}
    ordered = scored.sort(["molecule", "learned"], descending=[False, True])
    for (molecule,), group in ordered.group_by("molecule", maintain_order=True):
        out[molecule] = [
            (Candidate(s, k, float(v), src), bool(lab))
            for s, k, v, src, lab in group.select("smiles", "key", "learned", "source", "label").iter_rows()
        ]
    return out


def reciprocal_rank(labels: list[bool]) -> float:
    """1 / rank of the first labelled entry within the first MAX_RANK, else 0."""
    hits = [i for i, lab in enumerate(labels[:MAX_RANK]) if lab]
    return 1.0 / (hits[0] + 1) if hits else 0.0


def main() -> int:
    """Score the dump with A6, rerank with A10, write both run files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--run", required=True, help="run file that produced the dump (molecules, folds)")
    parser.add_argument("--name", required=True)
    parser.add_argument("--lam", type=float, default=0.35)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--query-lib", default="enveda-np-examples")
    args = parser.parse_args()

    run = json.loads(Path(args.run).read_text())
    rows = pl.read_parquet(args.dump)
    scored = learned_ranker.cross_fold(rows, seeds=range(args.seeds))
    lists = ranked_lists(scored)

    refs = ParquetReferenceSource(
        data_dir() / "train.parquet", max_abs_ppm=MAX_ABS_PPM, structures=load_structures()
    ).references(libraries=[args.query_lib])
    folds = sorted({int(f) for f in run["folds"].values()})
    holdout = build_holdout(refs, folds, set(TEST_ADDUCTS), MIN_BASE_PEAK, run.get("max_queries"))
    links = network.links(holdout.queries)
    print(f"{len(holdout.queries)} queries, {len(links)} linked", flush=True)

    rr_a6 = {m: 0.0 for m in run["rr"]}
    rr_net = dict(rr_a6)
    prefixes = sorted({m.split(":", 1)[0] for m in run["rr"] if ":" in m}) or [""]
    for prefix in prefixes:
        tag = f"{prefix}:" if prefix else ""
        part = {m[len(tag) :]: v for m, v in lists.items() if m.startswith(tag)}
        labels = {m: {c.key: lab for c, lab in v} for m, v in part.items()}
        reranked = network.rerank({m: [c for c, _ in v] for m, v in part.items()}, links, lam=args.lam)
        for m, cands in reranked.items():
            rr_a6[tag + m] = reciprocal_rank([lab for _, lab in part[m]])
            rr_net[tag + m] = reciprocal_rank([labels[m][c.key] for c in cands])

    for suffix, rr, ranker in (("-a6", rr_a6, "lightgbm"), ("", rr_net, f"lightgbm+network{args.lam:g}")):
        mrr = float(np.mean(list(rr.values())))
        out = Path("runs") / f"{args.name}{suffix}.json"
        out.write_text(json.dumps({**run, "ranker": ranker, "dump": args.dump, "mrr": mrr, "rr": rr}, indent=1))
        print(f"{ranker}: MRR {mrr:.4f} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
