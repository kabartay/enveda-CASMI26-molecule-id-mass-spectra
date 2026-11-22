# %% [markdown]
# # CASMI 2026: library search, a candidate pool and a learned ranker on CPU
#
# This notebook writes a full submission on Kaggle's CPU, offline. It builds everything that comes from the
# competition data inside the run, and loads only two small models trained beforehand.
#
# **What it does**
#
# 1. Builds the metric key (stereo-stripped, tautomer-canonical InChIKey14 from RDKit 2026.3.3) for every training
#    structure, and indexes the training spectra as a searchable library.
# 2. For each test molecule, gathers candidates from the training library, COCONUT, PubChemLite and a MassBank
#    index, by precursor mass and spectral similarity.
# 3. Scores each candidate with several channels (library cosine, analogue search, fragment explanation, a
#    spectrum-to-fingerprint network) and ranks them with a LightGBM lambdarank model.
# 4. Writes `submission.csv` and checks its format.
#
# **Inputs**
#
# | Dataset | Contents | Licence |
# |---|---|---|
# | competition data | spectra and training structures | CC BY-NC 4.0 (Enveda) |
# | `casmi-public-code` | the `casmi` package; RDKit 2026.3.3 and polars 2.1.0 wheels | MIT (RDKit BSD-3) |
# | `casmi-public-extra` | COCONUT keys, slim PubChemLite, MassBank index (permissive records) | CC BY-SA 4.0 |
# | `casmi-public-models` | LightGBM ranker and fingerprint MLP, trained on the competition data | CC BY-NC 4.0 |
#
# Sources and licences of the external data: `ATTRIBUTION.md` in `casmi-public-extra`. No competition data and
# no cache derived from it is uploaded anywhere: the structure keys and the library index
# are built below, in the run.
#
# FINDINGS: written in publish-public-notebook task 3.1, every number with its source in the repository's decision
# log. This line is replaced before the notebook is made public.

# %%
import glob
import os
import shutil
import subprocess
import sys
import time

# On Kaggle the inputs are under /kaggle/input. A local run points these at a directory laid out the same way
# (scripts/kaggle/run_public_local.sh).
INPUT = os.environ.get("CASMI_PUBLIC_INPUT", "/kaggle/input")
WORK = os.environ.get("CASMI_PUBLIC_WORK", "/kaggle/working")
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
WORKERS = int(os.environ.get("CASMI_WORKERS", os.cpu_count() or 4))
TIMES: dict[str, float] = {}


def find(pattern: str) -> str:
    """The single input path matching ``pattern`` (the first, if a dataset was unpacked twice)."""
    hits = sorted(glob.glob(os.path.join(INPUT, pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} under {INPUT}: is the dataset attached?")
    return hits[0]


print(f"Python {sys.version.split()[0]}, {os.cpu_count()} CPUs, workers {WORKERS}, on Kaggle: {ON_KAGGLE}")

# %% [markdown]
# ## Setup
#
# Kaggle's image ships polars 1.x and no RDKit. The metric's keys depend on the RDKit version, so the notebook
# installs RDKit 2026.3.3 (the metric's version) and polars 2.1.0 (the version the code is tested with) from the
# code dataset, offline.

# %%
start = time.time()
if ON_KAGGLE:
    wheel_dir = os.path.dirname(find("**/rdkit-2026.3.3-*.whl"))
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", "--find-links", wheel_dir,
         "rdkit==2026.3.3", "polars==2.1.0", "polars-runtime-32==2.1.0"],
        check=True,
    )  # fmt: skip
# Fail here in seconds, not after the cache build, if a dependency is missing.
subprocess.run(
    [sys.executable, "-c",
     "import numpy, pyarrow, polars, rdkit, scipy, lightgbm; "
     "print('numpy', numpy.__version__, '| pyarrow', pyarrow.__version__, '| polars', polars.__version__, "
     "'| rdkit', rdkit.__version__, '| scipy', scipy.__version__, '| lightgbm', lightgbm.__version__)"],
    check=True,
)  # fmt: skip

# The dataset may unpack the package with or without its top-level folder: copy it to a known place.
SRC = os.path.join(WORK, "src")
CACHE = os.path.join(WORK, "cache")
package = os.path.dirname(os.path.dirname(find("**/casmi/adapters/library_search.py")))
shutil.copytree(package, os.path.join(SRC, "casmi"), dirs_exist_ok=True)
extra = os.path.dirname(find("**/coconut.parquet"))
os.makedirs(CACHE, exist_ok=True)
shutil.copy(os.path.join(extra, "coconut.parquet"), CACHE)
shutil.copytree(os.path.join(extra, "external_index"), os.path.join(CACHE, "external_index"), dirs_exist_ok=True)
RANKER = os.path.dirname(find("**/casmi-public-models/**/ranker/ranker.json"))
FP_MODEL = find("**/casmi-public-models/**/fp_model/full.npz")
DATA = os.path.dirname(find("**/test.parquet"))
ENV = dict(
    os.environ,
    PYTHONPATH=SRC,
    CASMI_DATA=DATA,
    CASMI_CACHE=CACHE,
    CASMI_PUBCHEMLITE=os.path.join(extra, "pubchemlite.parquet"),
)
TIMES["setup"] = time.time() - start
print(f"data {DATA}\nranker {RANKER}\nfingerprint model {FP_MODEL}")


def run(step: str, *args: str) -> None:
    """Run ``python -m casmi ARGS`` as its own process, stop the notebook if it fails, and log its time."""
    began = time.time()
    subprocess.run([sys.executable, "-m", "casmi", *args], check=True, env=ENV)
    TIMES[step] = time.time() - began
    print(f"[{TIMES[step]:.0f} s] {step}: casmi {' '.join(args)}", flush=True)


# %% [markdown]
# ## Step 1: metric keys for the training structures
#
# Matching, deduplication and folds all use the metric's own key, computed with RDKit 2026.3.3, never the
# `inchikey14` column shipped in the data: the two differ for 4,467 training SMILES (1.6%), and a candidate that
# collapses to the answer's metric key counts as the answer.

# %%
run("structure keys", "build-key-cache", "--workers", str(WORKERS))

# %% [markdown]
# ## Step 2: the training spectra as a library
#
# One streaming pass over `train.parquet` (never loaded whole) cleans every usable training spectrum once and sorts
# them by ionisation mode and structure mass, so the references in a precursor's mass window are one contiguous
# slice.

# %%
run("library index", "build-library-index")

# %% [markdown]
# ## Step 3: candidates, channels and the ranker
#
# - `--pool`: candidates within 7 ppm of the precursor (1.5 ppm offset) from the training library, COCONUT and
#   PubChemLite (`--pubchemlite`), with a small popularity prior on the pooled order (`--popularity-weight 0.1`).
# - `--analog-weight 1`: analogue search (spectra of related structures in the library).
# - `--frag-weight 1`: how much of the spectrum each candidate's fragments explain.
# - `--external`: cosine search against the MassBank index.
# - `--fp-model`: the spectrum-to-fingerprint network's score per candidate, used only as a ranker feature
#   (`--fp-weight 0`).
# - `--ranker`: the LightGBM lambdarank model (four seeds) that orders each molecule's candidates from all of the
#   above. Its tie rule is stored with it (`ranker.json`) and applied as trained.

# %%
PIPELINE = [
    "--pool", "--pool-ppm", "7", "--pool-offset", "1.5",
    "--analog-weight", "1", "--frag-weight", "1",
    "--pubchemlite", "--popularity-weight", "0.1",
    "--external",
    "--fp-model", FP_MODEL, "--fp-weight", "0",
    "--ranker", RANKER,
]  # fmt: skip
SUBMISSION = os.path.join(WORK, "submission.csv")
run("predict", "predict", *PIPELINE, "--out", SUBMISSION)

# %% [markdown]
# ## Step 4: check and clean up
#
# `check-submission` checks the columns, one row per test molecule, 1 to 25 guesses each, none blank or
# containing `;`. Only `submission.csv` stays in the output.

# %%
run("check", "check-submission", SUBMISSION)
for scratch in (CACHE, SRC):
    shutil.rmtree(scratch, ignore_errors=True)
print("\n".join(f"{step:16s}{seconds:8.0f} s" for step, seconds in TIMES.items()))
print(f"{'total':16s}{sum(TIMES.values()):8.0f} s")
