"""Kaggle CPU kernel: train the spectrum-to-fingerprint MLP (A5) for validation and submission.

Inputs (all private): the competition data, casmi-wheels (RDKit 2026.3.3, polars 2.1.0) and casmi-code.
Builds the structure-key cache and the library index inside the run, then trains one model per
excluded fold (fold0-4.npz, for structure-disjoint validation) and one on everything (full.npz).
Output: /kaggle/working/fp_models/*.npz. The weights are derived from competition data, so this kernel
and its output stay private.
"""

import glob
import os
import shutil
import subprocess
import sys
import time

INPUT = "/kaggle/input"
EPOCHS = "20"


def find(pattern: str) -> str:
    """The single input path matching ``pattern``."""
    hits = glob.glob(os.path.join(INPUT, pattern), recursive=True)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def run(*args: str) -> None:
    """Run ``python -m casmi ...`` and stop the kernel if it fails."""
    start = time.time()
    subprocess.run([sys.executable, "-m", "casmi", *args], check=True, env=ENV)
    print(f"[{time.time() - start:.0f} s] casmi {' '.join(args)}", flush=True)


print(f"Python {sys.version.split()[0]}, {os.cpu_count()} CPUs", flush=True)
wheel_dir = os.path.dirname(find("**/rdkit-2026.3.3-*.whl"))
WHEELS = ["rdkit==2026.3.3", "polars==2.1.0", "polars-runtime-32==2.1.0"]
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", wheel_dir, *WHEELS],
    check=True,
)
subprocess.run([sys.executable, "-c", "import numpy, scipy, pyarrow, polars, rdkit"], check=True)
package = os.path.dirname(os.path.dirname(find("**/adapters/library_search.py")))
SRC = "/kaggle/working/src"
shutil.copytree(package, os.path.join(SRC, "casmi"), dirs_exist_ok=True)
ENV = dict(
    os.environ,
    PYTHONPATH=SRC,
    CASMI_DATA=os.path.dirname(find("**/train.parquet")),
    CASMI_CACHE="/kaggle/working/cache",
)
run("build-key-cache", "--workers", str(os.cpu_count() or 4))
run("build-library-index")
run("train-fingerprint", "--out", "/kaggle/working/fp_models", "--epochs", EPOCHS)
for scratch in ("/kaggle/working/cache", SRC):  # keep only the models
    shutil.rmtree(scratch, ignore_errors=True)
