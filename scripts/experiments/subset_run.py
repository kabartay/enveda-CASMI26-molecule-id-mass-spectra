"""Keep the molecules of a run whose id starts with one of the given prefixes, so that ``casmi compare`` can set a
ranker trained on a three-protocol mix against one trained on two.

Usage: .venv/bin/python scripts/experiments/subset_run.py IN.json OUT.json PREFIX [PREFIX ...]   e.g. c1: d:
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    """Write OUT.json with the kept molecules' reciprocal ranks and folds, and their mean as ``mrr``."""
    src, dst, prefixes = Path(sys.argv[1]), Path(sys.argv[2]), tuple(sys.argv[3:])
    run = json.loads(src.read_text())
    rr = {m: v for m, v in run["rr"].items() if m.startswith(prefixes)}
    folds = {m: f for m, f in run["folds"].items() if m in rr}
    record = {**run, "subset_of": str(src), "prefixes": list(prefixes), "rr": rr, "folds": folds}
    record["mrr"] = float(np.mean(list(rr.values()))) if rr else 0.0
    dst.write_text(json.dumps(record, indent=1))
    print(f"{dst}: {len(rr)} molecules, MRR {record['mrr']:.4f}")


if __name__ == "__main__":
    main()
