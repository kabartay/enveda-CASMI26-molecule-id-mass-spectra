"""Kaggle submission notebook (script kernel): offline, CPU only.

Inputs (attached as Kaggle datasets, all private):
  - the competition data, mounted at /kaggle/input/enveda-casmi26-molecule-id-mass-spectra
  - casmi-wheels: RDKit 2026.3.3 (the metric's version) and polars 2.1.0 (the tested version)
  - casmi-code: this repository's ``casmi`` package
  - casmi-extra: coconut.parquet (COCONUT metric-key cache), pubchemlite.parquet (slim PubChemLite),
    external_index/ (MassBank, permissive licences only), ranker-*/ (LightGBM rankers trained on the
    competition's training data, hence private) and fp_models/full.npz (A5 model, likewise private)

Steps: build the structure-key cache and the library index from train.parquet inside the run, then predict
test.parquet with the adopted pipeline (docs/DESIGN.md: pool + A2 + A3 + A4 + A8 + A9 + A6) and validate.
"""

import glob
import os
import shutil
import subprocess
import sys
import time

INPUT = "/kaggle/input"
RANKER = "ranker-noprior-fp2"  # a casmi-extra directory: ranker-noprior(-fp, -fp2), ranker-c300(np)
FP_MODEL = "fp_models/h2048s005-e120.npz"  # A5 fp_ll feature (weight 0), for a ranker trained with it; None otherwise
# Pool prior and list length the ranker was trained with. v3-v5 (default, best public LB): popularity 0.1, 100 kept.
# v6 / v7: ["--popularity-weight", "0", "--prior", "np_likeness=0", "--prior", "annotation=0", "--prior", "entries=0",
# "--pool-max", "300"] with ranker-c300 / ranker-c300np and FP_MODEL None (docs/SUBMISSION.md).
POOL_PRIOR = ["--popularity-weight", "0.1"]
# Finishing variant written as submission.csv (casmi.application.finishing): "" keeps the pipeline's own list, e.g.
# "lead80:tau=0.8" pins a library match with cosine >= 0.8 at rank 1, ":tail=0.15" adds a ranks 2-25 prior.
VARIANT = "net35:lam=0.35"
# PubChem tier (dmitriigluzdov/casmi26-pubchem-popularity-prior, attached): best-documented structures per molecule.
TIER_TOP_N = 0  # 0 = off
# With the tier: also the fingerprint model's best rows outside the documentation shortlist (needs FP_MODEL), and the
# ranking depth the ranker was trained with (ranker-fptier: TIER_FP_TOP_N 100, RANK_DEPTH 300). 0 / None = off.
TIER_FP_TOP_N = 0
RANK_DEPTH = None
# The commit run sees the visible test (copies of training spectra): its score means nothing, so it writes the sample
# submission in seconds. Kaggle's scoring rerun swaps in the hidden test, whose ids differ, and runs the full pipeline.
FAST_COMMIT = True
VISIBLE_TEST_IDS = "f300cbe427300469664a60d074db35c0f02cf2ad184f0778599ceec7175d6802"  # sha256 of sorted ids, 400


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


def visible_test(path: str) -> bool:
    """Whether ``path`` is the visible test, recognised by the hash of its sorted molecule ids."""
    import hashlib

    import pyarrow.parquet as pq

    ids = sorted(set(pq.read_table(path, columns=["molecule_id"]).column("molecule_id").to_pylist()))
    return hashlib.sha256("\n".join(ids).encode()).hexdigest() == VISIBLE_TEST_IDS


test_file = find("**/test.parquet")
if FAST_COMMIT and visible_test(test_file):
    shutil.copy(os.path.join(os.path.dirname(test_file), "sample_submission.csv"), "/kaggle/working/submission.csv")
    print("visible test: commit run writes the sample submission; the scoring rerun runs the pipeline", flush=True)
    if TIER_TOP_N:  # the scoring rerun would fail late on a bad mount: open the tier now (numpy only, seconds)
        # The code dataset may unpack with or without its top-level folder: copy it as the main path does.
        package = os.path.dirname(os.path.dirname(find("**/adapters/pubchem_tier.py")))
        shutil.copytree(package, "/kaggle/working/src/casmi", dirs_exist_ok=True)
        tier_root = os.path.dirname(find("**/pc_lsid.npy"))
        check = "from casmi.adapters.pubchem_tier import PubChemTier as T; t = T.load({!r}); print('tier rows', len(t))"
        subprocess.run(
            [sys.executable, "-c", check.format(tier_root)],
            check=True,
            env=dict(os.environ, PYTHONPATH="/kaggle/working/src"),
        )
        shutil.rmtree("/kaggle/working/src", ignore_errors=True)
    sys.exit(0)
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
        "import numpy, pyarrow, polars, rdkit, scipy, lightgbm; "
        "print('numpy', numpy.__version__, 'pyarrow', pyarrow.__version__, 'polars', polars.__version__, "
        "'rdkit', rdkit.__version__, 'scipy', scipy.__version__, 'lightgbm', lightgbm.__version__)",
    ],
    check=True,
)
# The dataset may unpack the package with or without its top-level folder: copy it to a known place.
package = os.path.dirname(os.path.dirname(find("**/adapters/library_search.py")))
SRC = "/kaggle/working/src"
shutil.copytree(package, os.path.join(SRC, "casmi"), dirs_exist_ok=True)
data_dir = os.path.dirname(find("**/test.parquet"))
CACHE = "/kaggle/working/cache"
extra = os.path.dirname(find("**/coconut.parquet"))
os.makedirs(CACHE, exist_ok=True)
shutil.copy(os.path.join(extra, "coconut.parquet"), CACHE)
shutil.copytree(os.path.join(extra, "external_index"), os.path.join(CACHE, "external_index"), dirs_exist_ok=True)

ENV = dict(
    os.environ,
    PYTHONPATH=SRC,
    CASMI_DATA=data_dir,
    CASMI_CACHE=CACHE,
    CASMI_PUBCHEMLITE=os.path.join(extra, "pubchemlite.parquet"),
)
PIPELINE = [
    "--pool", "--pool-ppm", "7", "--pool-offset", "1.5",
    "--analog-weight", "1", "--frag-weight", "1",
    "--pubchemlite", *POOL_PRIOR,
    "--external",
    "--ranker", os.path.join(extra, RANKER),
]  # fmt: skip
if FP_MODEL:
    PIPELINE += ["--fp-model", os.path.join(extra, FP_MODEL), "--fp-weight", "0"]
if TIER_TOP_N:
    PIPELINE += ["--tier", os.path.dirname(find("**/pc_lsid.npy")), "--tier-top-n", str(TIER_TOP_N)]
    if TIER_FP_TOP_N:
        PIPELINE += ["--tier-fp-top-n", str(TIER_FP_TOP_N)]
if RANK_DEPTH:
    PIPELINE += ["--rank-depth", str(RANK_DEPTH)]
if VARIANT:
    PIPELINE += ["--variant", VARIANT]
print(f"ranker {RANKER}, fingerprint model {FP_MODEL}, pool {' '.join(POOL_PRIOR)}, tier {TIER_TOP_N} "
      f"(+ fp {TIER_FP_TOP_N}), depth {RANK_DEPTH or 'default'}, variant {VARIANT or 'none'}", flush=True)  # fmt: skip
run("build-key-cache", "--workers", str(os.cpu_count() or 4))
run("build-library-index")
run("predict", *PIPELINE, "--out", "/kaggle/working/submission.csv")
if VARIANT:  # the variant's file becomes the submission (Kaggle scores only submission.csv)
    shutil.move(f"/kaggle/working/submission_{VARIANT.split(':')[0]}.csv", "/kaggle/working/submission.csv")
run("check-submission", "/kaggle/working/submission.csv")
for scratch in (CACHE, SRC):  # keep only submission.csv as output
    shutil.rmtree(scratch, ignore_errors=True)
