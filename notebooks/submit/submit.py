"""Kaggle submission notebook (script kernel): offline, CPU only.

Inputs (attached as Kaggle datasets, all private):
  - the competition data, mounted at /kaggle/input/enveda-casmi26-molecule-id-mass-spectra
  - casmi-wheels: RDKit 2026.3.3 (the metric's version) and polars 2.1.0 (the tested version)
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


print(f"Python {sys.version.split()[0]}, {os.cpu_count()} CPUs", flush=True)
wheel_dir = os.path.dirname(find("**/rdkit-2026.3.3-*.whl"))
WHEELS = ["rdkit==2026.3.3", "polars==2.1.0", "polars-runtime-32==2.1.0"]
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", wheel_dir, *WHEELS],
    check=True,
)
# Fail in seconds, not after the 30-minute cache build, if the image lacks a dependency.
subprocess.run(
    [
        sys.executable,
        "-c",
        "import numpy, pyarrow, polars, rdkit; "
        "print('numpy', numpy.__version__, 'pyarrow', pyarrow.__version__, 'polars', polars.__version__, "
        "'rdkit', rdkit.__version__)",
    ],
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
