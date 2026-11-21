"""Learned ranker (LightGBM, MIT): re-scores the merged candidates of a molecule from their features.

Training rows come from ``evaluate --dump-features`` (one row per merged candidate, with its fold and a
label). Every base feature is also expressed relative to the molecule's other candidates (gap to the
molecule's best, rank within the molecule), because the absolute value of a cosine or a prior means
less than how it compares with the alternatives. Several seeds are averaged to remove seed noise.

Validation is leave-one-fold-out over the dump's folds, so a molecule is always scored by models that
never saw it; the per-molecule reciprocal ranks go to a run file for the adoption rule.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from casmi.domain.candidates import MAX_RANK, Candidate, top_k
from casmi.domain.spectrum import MoleculeQuery

if TYPE_CHECKING:  # imported where used: LightGBM's OpenMP runtime must not meet torch's in one process
    import lightgbm as lgb

BASE_FEATURES = (
    "score",
    "library_cosine",
    "library_matched_peaks",
    "library_n_refs",
    "library_n_matching_refs",
    "library_mass_error_ppm",
    "pool_mass_error_ppm",
    "pool_np_likeness",
    "pool_annotation_level",
    "pool_n_entries",
    "pool_in_coconut",
    "pool_n_train_spectra",
    "pool_popularity",
    "pool_annotation_types",
    "pool_in_pubchemlite",
    "frag_explained",
    "analog_score",
    "analog_best_tanimoto",
    "fp_ll",
)
"""Candidate features the ranker reads; absent ones count as 0."""

RELATIVE = (
    "score",
    "library_cosine",
    "frag_explained",
    "analog_score",
    "analog_best_tanimoto",
    "pool_np_likeness",
    "pool_popularity",
    "fp_ll",
)
"""Features also given as gap to the molecule's best and as rank within the molecule."""

PARAMS = {
    "objective": "lambdarank",
    "metric": "map",
    "eval_at": [MAX_RANK],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
}

TIES = ("min", "ordinal")
"""How ``_rank`` features treat equal values. ``min`` (the default) gives ties one rank. ``ordinal`` (every ranker
saved before 2026-11-19) breaks them by row order, which is the pipeline's score order, so a feature constant in a
list passed the score rank, prior included, to the model."""


def with_relative_features(rows: pl.DataFrame, ties: str = "min") -> pl.DataFrame:
    """Add missing base features as 0, then per-molecule gaps, ranks (``ties`` as in ``TIES``) and the list size."""
    if ties not in TIES:
        raise ValueError(f"ties must be one of {TIES}, not {ties!r}")
    for name in BASE_FEATURES:
        if name not in rows.columns:
            rows = rows.with_columns(pl.lit(0.0).alias(name))
    rows = rows.with_columns([pl.col(n).cast(pl.Float64).fill_null(0.0) for n in BASE_FEATURES])
    rows = rows.with_columns(
        *[(pl.col(n) - pl.col(n).max().over("molecule")).alias(f"{n}_gap") for n in RELATIVE],
        *[pl.col(n).rank(ties, descending=True).over("molecule").cast(pl.Float64).alias(f"{n}_rank") for n in RELATIVE],
        pl.len().over("molecule").cast(pl.Float64).log1p().alias("log_n_candidates"),
        (pl.col("source") == "library").cast(pl.Float64).alias("from_library"),
    )
    return rows


def feature_names(drop: Collection[str] = ()) -> list[str]:
    """Column order of the model's input.

    Args:
        drop: Base features to leave out, with their ``_gap`` and ``_rank`` forms (for ablations).
    """
    names = [
        *BASE_FEATURES,
        *[f"{n}_gap" for n in RELATIVE],
        *[f"{n}_rank" for n in RELATIVE],
        "log_n_candidates",
        "from_library",
    ]
    dropped = set(drop)
    unknown = dropped - set(names)
    if unknown:
        raise ValueError(f"unknown features: {sorted(unknown)}")
    return [n for n in names if n not in dropped and n.removesuffix("_gap").removesuffix("_rank") not in dropped]


def _grouped(rows: pl.DataFrame, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    rows = rows.sort("molecule", maintain_order=True)
    x = rows.select(names).to_numpy()
    y = rows["label"].cast(pl.Int32).to_numpy()
    groups = rows.group_by("molecule", maintain_order=True).len()["len"].to_list()
    return x, y, groups


def train(
    rows: pl.DataFrame, seeds: Sequence[int] = (0, 1, 2, 3), rounds: int = 300, drop: Collection[str] = ()
) -> list[lgb.Booster]:
    """One LightGBM lambdarank model per seed on ``rows`` (already through ``with_relative_features``).

    ``drop`` leaves base features out (see ``feature_names``); the models remember the columns they use.
    """
    import lightgbm as lgb

    names = feature_names(drop)
    x, y, groups = _grouped(rows, names)
    data = lgb.Dataset(x, y, group=groups, feature_name=names, free_raw_data=False)
    return [lgb.train({**PARAMS, "seed": s}, data, num_boost_round=rounds) for s in seeds]


def predict(models: Sequence[lgb.Booster], rows: pl.DataFrame) -> np.ndarray:
    """Mean model score of each row (rows through ``with_relative_features``), on the models' own columns."""
    x = rows.select(models[0].feature_name()).to_numpy()
    return np.mean([m.predict(x) for m in models], axis=0)


def reciprocal_ranks(rows: pl.DataFrame, score: str) -> dict[str, float]:
    """Per-molecule reciprocal rank of the labelled candidate when ordered by ``score`` (0 beyond rank 25)."""
    ranked = rows.with_columns(pl.col(score).rank("ordinal", descending=True).over("molecule").alias("_r"))
    out = {m: 0.0 for m in ranked["molecule"].unique().to_list()}
    hits = ranked.filter(pl.col("label") & (pl.col("_r") <= MAX_RANK))
    for m, r in hits.select("molecule", "_r").iter_rows():
        out[m] = max(out[m], 1.0 / r)
    return out


def leader_safe(rows: pl.DataFrame, score: str, tau: float) -> pl.DataFrame:
    """Offline ``LeaderSafeRanker`` on a dump, in column ``leader_safe``.

    Each molecule's row with the highest ``library_cosine`` is lifted above the molecule's other rows
    when that cosine reaches ``tau``; every other row keeps ``score``.
    """
    cos = pl.col("library_cosine").cast(pl.Float64).fill_null(0.0) if "library_cosine" in rows.columns else pl.lit(0.0)
    rows = rows.with_row_index("_i").with_columns(cos.alias("_cos"))
    leader = pl.col("_i").sort_by("_cos", descending=True).first().over("molecule")
    pinned = (pl.col("_i") == leader) & (pl.col("_cos").max().over("molecule") >= tau)
    lifted = pl.col(score).max().over("molecule") + 1.0
    return rows.with_columns(pl.when(pinned).then(lifted).otherwise(pl.col(score)).alias("leader_safe")).drop(
        "_i", "_cos"
    )


def cross_fold(
    rows: pl.DataFrame, seeds: Sequence[int] = (0, 1, 2, 3), drop: Collection[str] = (), ties: str = "min"
) -> pl.DataFrame:
    """Leave-one-fold-out predictions in column ``learned``; ``drop`` as in ``train``, ``ties`` as in ``TIES``."""
    rows = with_relative_features(rows, ties)
    parts = []
    for fold in sorted(rows["fold"].unique().to_list()):
        test = rows.filter(pl.col("fold") == fold)
        models = train(rows.filter(pl.col("fold") != fold), seeds, drop=drop)
        parts.append(test.with_columns(pl.Series("learned", predict(models, test))))
    return pl.concat(parts)


def save(models: Sequence[lgb.Booster], directory: str | Path, ties: str = "min") -> None:
    """Write each model as text, the feature list and the tie rule its ``_rank`` features were built with."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(models):
        m.save_model(str(directory / f"model_{i}.txt"))
    (directory / "features.json").write_text(json.dumps(models[0].feature_name()))
    (directory / "ranker.json").write_text(json.dumps({"ties": ties}))


def load_ties(directory: str | Path) -> str:
    """The tie rule a saved ranker was trained with; ``ordinal`` for rankers saved before the rule was recorded."""
    meta = Path(directory) / "ranker.json"
    ties = json.loads(meta.read_text())["ties"] if meta.exists() else "ordinal"
    if ties not in TIES:
        raise ValueError(f"{directory}: unknown tie rule {ties!r}")
    return ties


def load(directory: str | Path) -> list[lgb.Booster]:
    """Models written by ``save``; refuses features this code does not compute or a mismatched model file."""
    directory = Path(directory)
    names = json.loads((directory / "features.json").read_text())
    if not set(names) <= set(feature_names()):
        raise ValueError(
            f"{directory} uses features this code does not compute: {sorted(set(names) - set(feature_names()))}"
        )
    import lightgbm as lgb

    models = [lgb.Booster(model_file=str(p)) for p in sorted(directory.glob("model_*.txt"))]
    if any(m.feature_name() != names for m in models):
        raise ValueError(f"{directory}: a model's features differ from features.json")
    return models


class LearnedRanker:
    """``CandidateRanker`` that replaces each candidate's score with the models' mean prediction.

    It sees what the training dump saw: the best ``max_candidates`` distinct keys after the tiered
    merge, so it must run last in the chain.
    """

    def __init__(self, models: Sequence[lgb.Booster], max_candidates: int = 200, ties: str = "min") -> None:
        self.models = list(models)
        self.max_candidates = max_candidates
        self.ties = ties

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates with learned scores."""
        candidates = top_k(candidates, self.max_candidates)
        if not candidates:
            return candidates
        rows = pl.DataFrame(
            [{"molecule": query.molecule_id, "source": c.source, "score": c.score, **c.features} for c in candidates],
            infer_schema_length=None,
        )
        scores = predict(self.models, with_relative_features(rows, self.ties))
        return [
            Candidate(c.smiles, c.key, float(s), c.source, c.features) for c, s in zip(candidates, scores, strict=True)
        ]
