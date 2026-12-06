# %% [markdown]
# # 🧪 CASMI 2026: why your offline CV lies, and a CPU-only pipeline built from scratch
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
# Sources and licences of the external data: `ATTRIBUTION.md` in `casmi-public-extra`. No competition data and no
# cache derived from it is uploaded anywhere: the structure keys and the library index are built below, in the run.

# %% [markdown]
# ## Where this stands
#
# - **Score.** This notebook scores **0.289** on the public LB. The same pipeline with an earlier, weaker fingerprint
#   model scored 0.290. On 6 December the public notebooks reach 0.517-0.526 (one lineage, built on V66AG with
#   ICEBERG/GLACIER forward simulation) and the top of the board 0.575, so this is not a top-scoring notebook.
# - **What it is instead.** A pipeline written from scratch that runs on CPU, built from the competition data inside
#   the run, with every component measured on the same check before it was kept. The findings below cost us
#   submissions; they may save you some.
# - **Known gaps.** Candidates come from PubChemLite (469,602 structures), not PubChem: a PubChem-scale tier lost
#   0.060 without retraining the ranker and 0.043 with a ranker trained on tier answers (Findings 4 and 6). No
#   forward simulation (ICEBERG, GLACIER), which the 0.52 notebooks use to order isomers. These are where the
#   distance to 0.52 most likely is.
#
# All numbers below are our own measurements. "Offline" means our check: 250 queries whose structure also has
# spectra from another library in the training data ("class 1"), and 250 queries whose structure is hidden from the
# library altogether ("disjoint"), five structure-disjoint folds, MRR@25 on the metric key.

# %% [markdown]
# ## Finding 1: offline and LB move in opposite directions on "known natural product" features
#
# | Kernel | Ranker change | Offline (mixed check) | Public LB |
# |---|---|---|---|
# | v3 | with prior features (PubChem popularity, COCONUT entries, annotation level) | 0.904 | 0.219 |
# | v4 | the same ranker without them | 0.806 | 0.289 |
# | v6 | also shared tie ranks, no COCONUT membership or NP-likeness, 300 pool candidates | 0.687 | 0.272 |
# | v7 | v6 with COCONUT membership and NP-likeness back | 0.725 | 0.245 |
#
# Every feature that says "this is a studied, catalogued compound" gained offline and lost on the LB. The reason is
# in the check itself: every structure in the training data has public spectra, so it is a studied compound. Among
# zero-spectra candidates in our pool, the answer is in COCONUT for 99.6% of queries against 55.5% of the other
# candidates, and in PubChemLite for 92% against 27%. A test answer with no public spectra lacks exactly these marks.
# No subset or weighting of the training data reproduced the LB order. So we kept two judges: the offline check for
# library-matchable molecules, the LB for everything else.
#
# Caution: the public split is about 125 molecules, so one molecule moving from rank 2 to rank 1 is worth about
# 0.004, and a 0.027 drop is a handful of molecules.

# %% [markdown]
# ## Finding 2: a tie leak in rank features
#
# The ranker sees each channel's score and its rank within the molecule's list. With ordinal ranking, ties are
# broken by row order, and row order is the pipeline's score order, prior included. A channel that is constant
# within a list (a fingerprint score of 0 when no model ran, a library cosine of 0 for every pool candidate) then
# passes the prior to the ranker through its rank. A ranker trained without the prior still put 7.7% of its gain on
# such a rank. Giving tied rows a shared rank closed it: the disjoint check fell from 0.742 to 0.590, so 0.15 of
# that score came through the ties.
#
# The ranker shipped here still uses ordinal ties (stored in `ranker.json`). The LB run with shared ties (v6)
# changed four things at once and lost 0.018, so shared ties alone are untested on the LB. If you build rank
# features, decide on ties deliberately and use the same rule in training and prediction.

# %% [markdown]
# ## Finding 3: the fingerprint network: width beats epochs, and held-out loss is the wrong stopping rule
#
# The network maps a binned spectrum to 2,048 Morgan bits. Measured as fingerprint-only MRR (the answer's rank
# among the disjoint check's pool candidates by the fingerprint score alone):
#
# | Hidden layers | Synthetic-only structures kept per epoch | 20 epochs | 60 epochs | 120 epochs | 300 epochs |
# |---|---|---|---|---|---|
# | 1,024 x 1,024 | 20% | 0.365 | 0.413 | 0.414 | not run |
# | 2,048 x 2,048 | 20% | 0.421 | 0.467 | not run | not run |
# | 2,048 x 2,048 | 5% | not run | 0.503 | **0.513** | 0.478 |
#
# - Width gained +0.054 at 60 epochs (95% CI +0.027 to +0.082, every fold); more epochs on the narrow model gained
#   nothing after 60.
# - Keeping fewer synthetic-only structures (training structures with no other spectra) per epoch helped the wide
#   model.
# - The held-out binary cross-entropy was lowest at epochs 27-30 and rose after, while the ranking kept improving to
#   epoch 120: the bit probabilities grow overconfident, but the order of candidates still improves. We stopped on
#   the ranking measure at checkpoints, not on the loss. Past 150 epochs it overfits (300: 0.478).
# - In the full pipeline, as one ranker feature, the 120-epoch model raised the mixed check from 0.806 to 0.821
#   (+0.014, CI +0.001 to +0.027, every fold gains). On the public LB it moved nothing: 0.290 with the old model,
#   0.289 with this one. A better fingerprint model, by every offline measure, is one more case of Finding 1. The
#   model shipped here is the new one.
# - Training on an Apple M3 Max GPU (MPS) took 31 min for five fold models against about 90 min on CPU, and scored
#   0.493 against 0.513 at 120 epochs, lower on 4 of 5 folds: compare variants on one trainer.

# %% [markdown]
# ## Finding 4: rank-1 protection, finishing steps, and a candidate source that cost 0.060
#
# One change at a time on this notebook's lists, public LB:
#
# | Change after the ranker | Public LB |
# |---|---|
# | none (this notebook) | 0.289 |
# | a library match with cosine >= 0.8 pinned at rank 1 | 0.289 |
# | 0.15 x PubChemLite popularity added on ranks 2-25, rank 1 kept | 0.283 |
# | in-test molecular network (lambda 0.35) on the top 25 | 0.291 |
# | 100 candidates per molecule added from a PubChem-scale tier, ranker not retrained | 0.229 |
# | that tier plus 100 chosen by the fingerprint network, ranker trained on tier answers (Finding 6) | 0.246 |
#
# - Pinning strong library matches at rank 1 changed nothing: the ranker already puts them first.
# - Everything after the ranker moved the score by -0.006 to +0.002. Finishing will not close the gap to 0.49.
# - The PubChem-scale tier lost 0.060. On the visible test, where library matches hold rank 1, it changed rank 1 in
#   only 2 of 400 lists, so a local run could not show the loss. Most hidden-test molecules lack a library match,
#   and there a ranker that never saw these candidates in training is most likely what moved rank 1. Retrained with
#   them, the ranker gained +0.0036 offline (95% CI -0.0095 to +0.0170, two of five folds lose), but that check
#   could not see the tier at all (Finding 6). Never ship a candidate source the ranker was not trained on, and do
#   not judge one on the visible test.

# %% [markdown]
# ## Finding 5: a better library score that the ranker does not need
#
# Two library-search options from public notebooks, entropy similarity (Li et al., Nat. Methods 2021) and averaging
# over a structure's spectra, each raised the class-1 check before the ranker: 0.906 to 0.924 and to 0.929. With
# the ranker retrained on their scores, neither held up on the mixed check (0.821 with this notebook's settings):
# entropy +0.008 (95% CI -0.004 to +0.020, two of five folds lose), averaging -0.010 (every fold loses). The ranker
# already recovers what a better library score gives. Judge a change after the ranker, retrained, not before it.

# %% [markdown]
# ## Finding 6: count the answers your check lets a new source propose
#
# The PubChem-scale tier only adds structures that are not already in our candidate pool. Every answer in our
# check is a training structure, so it is already in the pool: the disjoint check held **no** tier answers, and the
# ranker retrained in Finding 4 never saw a correct tier candidate. Its +0.0036 measured nothing about the tier.
#
# - **Fix: an "outside" check.** Remove each fold's answers from the pool, so that only the tier can propose them.
#   Then 239 of 250 answers come from the tier.
# - **Choosing tier rows.** Ordered by documentation (PubChem substance and literature counts), the tier's top 100
#   held the answer for 84.0% of queries; adding the fingerprint network's top 100 of the rest raised that to 90.0%
#   (every fold gains).
# - **Ranker trained on class 1 + disjoint + outside.** On the outside check it scores 0.836, where a pool-only
#   pipeline scores 0 by construction. On molecules whose answer is in the pool it lost 0.013 (95% CI -0.031 to
#   +0.002, every fold loses); about two thirds of that comes from the 200 extra distractors per molecule.
# - **Public LB 0.246**: better than the untrained tier (0.229), still 0.043 below this notebook. The outside score
#   did not transfer: held-out answers are studied compounds that documentation already ranks well (Finding 1),
#   which the hidden answers are not.
#
# Before judging a candidate source offline, count how many answers in your check it can propose at all.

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
