"""Kaggle submission notebook (script kernel): offline, CPU only.

Inputs (attached as Kaggle datasets, all private):
  - the competition data, mounted at /kaggle/input/enveda-casmi26-molecule-id-mass-spectra
  - casmi-wheels: the RDKit 2026.3.3 wheel (the metric's version)
  - casmi-code: this repository's ``casmi`` package

Steps: build the structure-key cache and the library index from train.parquet inside the run (derived
data is never uploaded), then predict test.parquet and validate the submission.
"""

import glob
import os
import shutil
import subprocess
import sys
import time

INPUT = "/kaggle/input"


def find(pattern: str) -> str:
    """The single input path matching ``pattern``."""
    hits = glob.glob(os.path.join(INPUT, pattern), recursive=True)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def run(*args: str) -> None:
    """Run ``python -m casmi ...`` and stop the notebook if it fails."""
    start = time.time()
    subprocess.run([sys.executable, "-m", "casmi", *args], check=True, env=ENV)
    print(f"[{time.time() - start:.0f} s] casmi {' '.join(args)}", flush=True)


wheel_dir = os.path.dirname(find("**/rdkit-2026.3.3-*.whl"))
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", wheel_dir, "rdkit==2026.3.3"],
    check=True,
)
# The dataset may unpack the package with or without its top-level folder: copy it to a known place.
package = os.path.dirname(os.path.dirname(find("**/adapters/library_search.py")))
SRC = "/kaggle/working/src"
shutil.copytree(package, os.path.join(SRC, "casmi"), dirs_exist_ok=True)
data_dir = os.path.dirname(find("**/test.parquet"))

ENV = dict(
    os.environ,
    PYTHONPATH=SRC,
    CASMI_DATA=data_dir,
    CASMI_CACHE="/kaggle/working/cache",
)
run("build-key-cache", "--workers", str(os.cpu_count() or 4))
run("build-library-index")
run("predict", "--out", "/kaggle/working/submission.csv")
run("check-submission", "/kaggle/working/submission.csv")
for scratch in ("/kaggle/working/cache", SRC):  # keep only submission.csv as output
    shutil.rmtree(scratch, ignore_errors=True)
