"""Command-line entry point and composition root: the only place adapters are wired into use cases.

Usage::

    .venv/bin/python -m casmi check-submission submissions/x.csv
    .venv/bin/python -m casmi predict --out submissions/smoke.csv          # no generators: fallback only
    .venv/bin/python -m casmi holdout-stats --fold 0 --library enveda-np-examples
    .venv/bin/python -m casmi build-library-index
    .venv/bin/python -m casmi evaluate --fold 0 --name lib-max-10ppm
    .venv/bin/python -m casmi compare runs/a.json runs/b.json

``CASMI_DATA`` overrides the data directory (``data/raw`` locally, the dataset mount on Kaggle).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.adapters import (
    coconut,
    external_library,
    fingerprint_model,
    learned_ranker,
    network,
    pubchemlite,
    structure_cache,
)
from casmi.adapters.analogs import AnalogScorer, Representatives
from casmi.adapters.fragments import FragmentScorer
from casmi.adapters.library_index import LibraryIndex
from casmi.adapters.library_search import AGGREGATIONS, SIMILARITIES, LibrarySearchConfig, LibrarySearchGenerator
from casmi.adapters.parquet_spectra import ParquetQuerySource, ParquetReferenceSource
from casmi.adapters.pool_retrieval import (
    CandidatePool,
    PoolRetrievalConfig,
    PoolRetrievalGenerator,
    PriorWeights,
    TieredRanker,
)
from casmi.adapters.pubchem_tier import PubChemTier, TierAnnotator, TierConfig, TierGenerator
from casmi.adapters.rdkit_structures import RdkitKeyer
from casmi.adapters.structure_cache import StructureCache
from casmi.adapters.submission_csv import CsvSubmission, SubmissionError, read, validate
from casmi.application.evaluate import Evaluation, HoldoutSet, adoption_rule, build_holdout, evaluate
from casmi.application.finishing import Variant, by_order, parse_variant
from casmi.application.identify import FALLBACK_SMILES, IdentifyMolecules, RankerChain
from casmi.application.leader import LeaderSafeRanker
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.candidates import MAX_RANK, top_k
from casmi.domain.spectrum import MoleculeQuery

KEY_CACHE = "structure_keys.parquet"
COCONUT_CACHE = "coconut.parquet"
DUMP_RANK = 200
EXTERNAL_INDEX = "external_index"
MASSBANK_MSP = Path("data/external/massbank/MassBank_NISTformat.msp")
MASSBANK_JSON = Path("data/external/massbank/MassBank.json")
COCONUT_CSV = Path("data/external/coconut/coconut_csv_lite-11-2026.csv")
LIBRARY_INDEX = "library_index"
# References and held-out queries: drop spectra whose precursor disagrees with the label by more than
# this (the test dropped inconsistent precursors; 4.7% of training rows exceed 20 ppm, docs/DATA.md).
MAX_ABS_PPM = 20.0
MIN_BASE_PEAK = 1000.0  # the test dropped spectra with a raw base peak below 1,000 counts


def data_dir() -> Path:
    """Directory holding ``train.parquet``, ``test.parquet`` and ``sample_submission.csv``."""
    return Path(os.environ.get("CASMI_DATA", "data/raw"))


def cmd_check_submission(args: argparse.Namespace) -> int:
    """Validate a submission file against the test molecules."""
    test_ids = [q.molecule_id for q in ParquetQuerySource(args.test or data_dir() / "test.parquet").queries()]
    try:
        validate(read(args.path), test_ids)
    except SubmissionError as err:
        print(f"REJECTED: {err}")
        return 1
    print(f"OK: {len(test_ids)} molecules")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Run the identification pipeline on the test file and write a submission."""
    queries = ParquetQuerySource(data_dir() / "test.parquet").queries()
    index_path = cache_dir() / LIBRARY_INDEX
    generators: list = []
    ranker = None
    index = None
    if index_path.exists():
        index = LibraryIndex.load(index_path)
        generators.append(LibrarySearchGenerator(index, search_config(args)))
    else:
        print(f"warning: {index_path} missing; run `python -m casmi build-library-index`")
    external = load_external() if args.external else None
    if external is not None:
        generators.append(LibrarySearchGenerator(external, search_config(args)))
    pool = load_pool(index, args.pubchemlite) if args.pool else None
    if pool is not None:
        pool_generator = PoolRetrievalGenerator(
            pool,
            PoolRetrievalConfig(
                ppm=pool_ppm(args),
                mass_offset_ppm=pool_offset(args),
                weights=prior_weights(args),
                max_candidates=args.pool_max,
            ),
        )
        generators.append(pool_generator)
        fp_model = fingerprint_model.FingerprintMLP.load(args.fp_model) if args.fp_model else None
        tier = tier_generator(args.tier, pool_generator, pool_ppm(args), pool_offset(args), args, fp_model)
        if tier is not None:
            generators.append(tier)
        ranker = pool_ranker(
            args.frag_weight,
            args.analog_weight,
            index,
            None,
            pool_offset(args),
            args.ranker,
            args.leader_tau,
            fp_model=fp_model,
            fp_weight=args.fp_weight,
            tier=tier,
            depth=args.rank_depth,
        )
    pipeline = IdentifyMolecules(generators=generators, ranker=ranker, max_rank=args.rank_depth or DUMP_RANK)
    lists = {q.molecule_id: pipeline.candidates_for(q) for q in queries}
    variants = [Variant("main", network_lam=args.network_lam), *(parse_variant(v) for v in args.variant or [])]
    neighbours = network.links(queries) if any(v.network_lam > 0 for v in variants) else {}
    demoted = synthetic_only_keys(index, pool) if any(v.demote for v in variants) and index is not None else set()
    out = Path(args.out)
    for variant in variants:
        path = out if variant.name == "main" else out.with_name(f"{out.stem}_{variant.name}{out.suffix}")
        predictions = finish(lists, queries, variant, neighbours, demoted)
        CsvSubmission(path, [q.molecule_id for q in queries]).write(predictions)
        print(f"wrote {path}: {len(predictions)} molecules ({variant})")
    return 0


def finish(
    lists: dict[str, list],
    queries: list[MoleculeQuery],
    variant: Variant,
    neighbours: dict[str, dict[str, float]],
    demoted: set[str] | None = None,
) -> dict[str, list[str]]:
    """Submitted SMILES per molecule after a variant's finishing: network on the first 25, leader pin, tail prior.

    ``lists`` are the pipeline's wide best-first lists; the main variant without a network keeps their first 25.
    """
    if variant.network_lam > 0:
        top = network.rerank({m: c[:MAX_RANK] for m, c in lists.items()}, neighbours, lam=variant.network_lam)
        lists = {m: by_order([*top[m], *c[MAX_RANK:]]) for m, c in lists.items()}
    chain = variant.ranker(demoted or ())
    out = {}
    for query in queries:
        ranked = top_k(chain.rank(query, lists[query.molecule_id]), MAX_RANK)
        out[query.molecule_id] = [c.smiles for c in ranked] or [FALLBACK_SMILES]
    return out


def cache_dir() -> Path:
    """Directory for derived caches (``CASMI_CACHE``, default ``data/cache``)."""
    return Path(os.environ.get("CASMI_CACHE", "data/cache"))


def load_structures() -> StructureCache | None:
    """The structure-key cache if it has been built, else ``None`` (with a warning)."""
    path = cache_dir() / KEY_CACHE
    if not path.exists():
        print(f"warning: {path} missing, using shipped inchikey14; run `python -m casmi build-key-cache`")
        return None
    return StructureCache.load(path)


def cmd_build_key_cache(args: argparse.Namespace) -> int:
    """Compute the metric key, formula and mass of every training SMILES once."""
    start = time.time()
    table = structure_cache.build(data_dir() / "train.parquet", cache_dir() / KEY_CACHE, args.workers)
    unparsed = table["key"].null_count()
    differs = table.filter(pl.col("key") != pl.col("shipped_ik14")).height
    print(
        f"{table.height} SMILES in {time.time() - start:.0f} s; {unparsed} without key; "
        f"{differs} with metric key != shipped inchikey14"
    )
    return 0


def cmd_build_coconut_cache(args: argparse.Namespace) -> int:
    """Key every COCONUT row (parent molecule, metric key, formula, mass) and keep one row per key."""
    start = time.time()
    table, n_rows, unkeyed = coconut.build(args.csv, cache_dir() / COCONUT_CACHE, args.workers)
    print(
        f"{n_rows} COCONUT rows in {time.time() - start:.0f} s; {unkeyed} without key; "
        f"{table.height} distinct metric keys; peak RSS {peak_rss_gb():.1f} GB"
    )
    return 0


def cmd_holdout_stats(args: argparse.Namespace) -> int:
    """Count the held-out queries a fold yields (a quick check of the fold plumbing)."""
    refs = ParquetReferenceSource(
        data_dir() / "train.parquet", max_abs_ppm=args.max_ppm, structures=load_structures()
    ).references(libraries=args.library or None)
    holdout = build_holdout(refs, [args.fold])
    sizes = Counter(len(q.spectra) for q in holdout.queries)
    print(f"fold {args.fold}: {len(holdout.queries)} structures, {sum(k * v for k, v in sizes.items())} spectra")
    return 0


def peak_rss_gb() -> float:
    """Peak resident memory of this process so far (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6


def pool_ppm(args: argparse.Namespace) -> float:
    """Pool window (ppm): ``--pool-ppm``, else the library-search ``--ppm``."""
    return args.ppm if args.pool_ppm is None else args.pool_ppm


def pool_offset(args: argparse.Namespace) -> float:
    """Pool precursor offset (ppm): ``--pool-offset``, else ``--mass-offset``."""
    return args.mass_offset if args.pool_offset is None else args.pool_offset


def prior_weights(args: argparse.Namespace) -> PriorWeights:
    """Pool prior weights: the defaults, ``--popularity-weight``, then each ``--prior NAME=WEIGHT`` override."""
    values = {"popularity": args.popularity_weight}
    fields = set(PriorWeights.__dataclass_fields__)
    for item in args.prior or []:
        name, sep, value = item.partition("=")
        if not sep or name not in fields:
            raise SystemExit(f"--prior expects NAME=WEIGHT with NAME in {sorted(fields)}, got {item!r}")
        values[name] = float(value)
    return PriorWeights(**values)


def search_config(args: argparse.Namespace) -> LibrarySearchConfig:
    """Library-search settings from the command line."""
    return LibrarySearchConfig(
        ppm=args.ppm,
        cosine_floor=args.floor,
        aggregation=args.aggregation,
        similarity=args.similarity,
        mass_offset_ppm=args.mass_offset,
    )


def cmd_build_library_index(args: argparse.Namespace) -> int:
    """Clean and index every usable training spectrum once."""
    structures = load_structures()
    if structures is None:
        return 1
    start = time.time()
    refs = ParquetReferenceSource(data_dir() / "train.parquet", max_abs_ppm=MAX_ABS_PPM, structures=structures)
    index = LibraryIndex.build(refs.references())
    index.save(cache_dir() / LIBRARY_INDEX)
    print(
        f"{index.n_spectra} spectra, {len(index.keys)} structures, {index.peak_mz.size} peaks in "
        f"{time.time() - start:.0f} s; peak RSS {peak_rss_gb():.1f} GB"
    )
    return 0


def synthetic_only_keys(index: LibraryIndex, pool: CandidatePool | None, library: str = "enveda-180") -> set[str]:
    """Training structures whose every spectrum comes from ``library`` and that COCONUT does not hold (E180X)."""
    code = index.libraries.index(library)
    n = len(index.keys)
    total = np.bincount(index.spec_structure, minlength=n)
    synthetic = np.bincount(index.spec_structure[index.spec_library == code], minlength=n)
    keys = {index.keys[i] for i in np.nonzero((total > 0) & (synthetic == total))[0]}
    if pool is not None:
        keys -= {k for k, c in zip(pool.keys, pool.in_coconut, strict=True) if c}
    return keys


def pool_ranker(
    frag_weight: float,
    analog_weight: float = 0.0,
    index: LibraryIndex | None = None,
    allowed: np.ndarray | None = None,
    mass_offset_ppm: float = 0.0,
    learned: Path | None = None,
    leader_tau: float | None = None,
    fp_model: fingerprint_model.FingerprintMLP | None = None,
    fp_weight: float = 0.0,
    tier: TierGenerator | None = None,
    depth: int | None = None,
) -> RankerChain:
    """Rescoring of pool candidates (analogues, then fragments, when their weight > 0), then the tiered merge.

    With a tier, every candidate first gets the tier's documentation features (for priors after the ranker).
    ``depth`` sets the fragment and fingerprint scoring depth and the learned ranker's list length together
    (default: 100, 200 and ``DUMP_RANK``, as the shipped rankers were trained).
    """
    rankers: list = [TierAnnotator(tier)] if tier is not None else []
    if analog_weight > 0 and index is not None:
        reps = Representatives.build(index, allowed)
        rankers.append(AnalogScorer(index, reps, weight=analog_weight, mass_offset_ppm=mass_offset_ppm))
    if fp_model is not None:  # weight 0 adds the fp_ll feature for the learned ranker only
        rankers.append(fingerprint_model.FingerprintScorer(fp_model, weight=fp_weight, top_n=depth or 200))
    if frag_weight > 0:
        rankers.append(FragmentScorer(weight=frag_weight, top_n=depth or 100))
    rankers.append(TieredRanker())
    if learned is not None:
        rankers.append(
            learned_ranker.LearnedRanker(
                learned_ranker.load(learned), max_candidates=depth or DUMP_RANK, ties=learned_ranker.load_ties(learned)
            )
        )
    if leader_tau is not None:
        rankers.append(LeaderSafeRanker(leader_tau))
    return RankerChain(rankers)


def tier_generator(
    root: Path | None,
    pool: PoolRetrievalGenerator,
    ppm: float,
    offset: float,
    args: argparse.Namespace,
    fp_model: fingerprint_model.FingerprintMLP | None = None,
) -> TierGenerator | None:
    """The PubChem tier generator over ``root`` (``None`` without one); it skips keys the pool can propose.

    With ``--tier-fp-top-n`` > 0 and a fingerprint model, the tier also proposes the model's best rows outside its
    documentation shortlist.
    """
    if root is None:
        return None
    fp_top_n = getattr(args, "tier_fp_top_n", 0)
    if fp_top_n > 0 and fp_model is None:
        raise SystemExit("--tier-fp-top-n needs a fingerprint model (--fp-model, or --fp-models in evaluate)")
    skip = {k for k, ok in zip(pool.pool.keys, pool.proposable, strict=True) if ok}
    config = TierConfig(
        ppm=ppm,
        mass_offset_ppm=offset,
        top_n=args.tier_top_n,
        popularity=pool.config.weights.popularity,
        fp_top_n=fp_top_n,
    )
    scorer = fingerprint_model.FingerprintSelector(fp_model) if fp_top_n > 0 and fp_model is not None else None
    return TierGenerator(PubChemTier.load(root), RdkitKeyer(), config, skip, scorer)


def load_external() -> LibraryIndex | None:
    """The external library index (A9), or ``None`` with a warning when it has not been built."""
    path = cache_dir() / EXTERNAL_INDEX
    if not (path / "meta.json").exists():
        print(f"warning: {path} missing; run `python -m casmi build-external-index`")
        return None
    return LibraryIndex.load(path)


def cmd_build_external_index(args: argparse.Namespace) -> int:
    """Index the permissively licensed MS2 records of a MassBank release (A9)."""
    start = time.time()
    allowed = external_library.allowed_records(args.json)
    refs = external_library.read_msp(args.msp, allowed, args.library)
    index = LibraryIndex.build(refs)
    index.save(cache_dir() / EXTERNAL_INDEX)
    print(
        f"{len(allowed)} permissive records, {len(refs)} usable MS2 spectra, {index.n_spectra} indexed, "
        f"{len(index.keys)} structures in {time.time() - start:.0f} s"
    )
    return 0


def load_pool(index: LibraryIndex | None, with_pubchemlite: bool = False) -> CandidatePool | None:
    """COCONUT cache, the indexed training structures and optionally PubChemLite; ``None`` without the cache.

    ``CASMI_PUBCHEMLITE`` overrides the PubChemLite path (CSV, or the slim parquet ``load`` writes).
    """
    path = cache_dir() / COCONUT_CACHE
    if not path.exists():
        print(f"warning: {path} missing; run `python -m casmi build-coconut-cache`")
        return None
    extra = pubchemlite.load(os.environ.get("CASMI_PUBCHEMLITE", pubchemlite.DEFAULT_CSV)) if with_pubchemlite else None
    return CandidatePool.build(pl.read_parquet(path), index, extra)


def library_evaluation(
    index: LibraryIndex,
    holdout: HoldoutSet,
    config: LibrarySearchConfig,
    protocol: str,
    hidden_libs: list[str],
    pool: CandidatePool | None = None,
    frag_weight: float = 0.0,
    analog_weight: float = 0.0,
    dump: list[dict] | None = None,
    popularity_weight: float = 0.0,
    external: LibraryIndex | None = None,
    network_lam: float = 0.0,
    fp_models: Path | None = None,
    fp_weight: float = 0.0,
    pool_ppm: float | None = None,
    pool_offset: float | None = None,
    prior: PriorWeights | None = None,
    pool_max: int = PoolRetrievalConfig().max_candidates,
    tier_args: argparse.Namespace | None = None,
    depth: int | None = None,
) -> tuple[Evaluation, set[str]]:
    """Score library search (and pool retrieval, if given) fold by fold, each fold with its own mask.

    A training structure left with no spectra by the fold's mask is hidden from the pool's training
    part too: it loses the ``measured`` prior and stays proposable only if COCONUT holds it.
    With ``dump``, every merged candidate (up to ``DUMP_RANK`` per molecule) is appended to it as a row
    of features, fold, rank and label (key equals the answer), for training a ranker.
    ``pool_ppm`` and ``pool_offset`` set the pool window apart from library search (default: the same).
    ``prior`` replaces the pool's prior weights (default: the defaults with ``popularity_weight``);
    ``pool_max`` is how many pool candidates, best prior first, go on to rescoring. ``depth`` is the ranking depth
    (``pool_ranker``) and the dump's list length (default ``DUMP_RANK``).

    Returns:
        The evaluation over all molecules and the molecules whose structure keeps library spectra.
    """
    predictions: dict[str, list[str]] = {}
    lists: dict[str, list] = {}
    with_spectra: set[str] = set()
    pool_ppm = config.ppm if pool_ppm is None else pool_ppm
    pool_offset = config.mass_offset_ppm if pool_offset is None else pool_offset
    for fold in sorted(set(holdout.folds.values())):
        if protocol == "class1":
            allowed = index.mask_excluding(hidden_libs, [fold])
        else:
            allowed = index.mask_excluding_structures([fold])
        in_library = index.structures_with_spectra(allowed)
        queries = [q for q in holdout.queries if holdout.folds[q.molecule_id] == fold]
        generators: list = [LibrarySearchGenerator(index, config, allowed)]
        if external is not None:
            ext_allowed = None if protocol == "class1" else external.mask_excluding_structures([fold])
            generators.append(LibrarySearchGenerator(external, config, ext_allowed))
        ranker = None
        if pool is not None:
            hidden = set(index.keys) - in_library
            pool_generator = PoolRetrievalGenerator(
                pool,
                PoolRetrievalConfig(
                    ppm=pool_ppm,
                    mass_offset_ppm=pool_offset,
                    weights=prior if prior is not None else PriorWeights(popularity=popularity_weight),
                    max_candidates=pool_max,
                ),
                hidden,
                {q.molecule_id for q in queries} if protocol == "outside" else (),
            )
            generators.append(pool_generator)
            fp_model = fingerprint_model.FingerprintMLP.load(fp_models / f"fold{fold}.npz") if fp_models else None
            tier = None
            if tier_args is not None and tier_args.tier is not None:
                tier = tier_generator(tier_args.tier, pool_generator, pool_ppm, pool_offset, tier_args, fp_model)
                generators.append(tier)
            ranker = pool_ranker(
                frag_weight,
                analog_weight,
                index,
                allowed,
                pool_offset,
                fp_model=fp_model,
                fp_weight=fp_weight,
                tier=tier,
                depth=depth,
            )
        if network_lam > 0:
            pipeline = IdentifyMolecules(generators, ranker)
            lists |= {q.molecule_id: pipeline.candidates_for(q) for q in queries}
        elif dump is None:
            predictions |= IdentifyMolecules(generators, ranker)(queries)
        else:
            wide = IdentifyMolecules(generators, ranker, max_rank=depth or DUMP_RANK)
            for q in queries:
                ranked = wide.candidates_for(q)
                predictions[q.molecule_id] = [c.smiles for c in ranked[:MAX_RANK]] or [wide.fallback_smiles]
                for rank, c in enumerate(ranked):
                    row = {"molecule": q.molecule_id, "fold": fold, "key": c.key, "smiles": c.smiles}
                    row["source"] = c.source
                    row |= {"rank": rank, "score": c.score, "label": c.key == q.molecule_id, **c.features}
                    dump.append(row)
        with_spectra |= {q.molecule_id for q in queries if q.molecule_id in in_library}
    if network_lam > 0:  # the whole held-out set is the batch, as the whole test file is at prediction
        lists = network.rerank(lists, network.links(holdout.queries), lam=network_lam)
        predictions = {m: [c.smiles for c in cands] or ["C"] for m, cands in lists.items()}
    return evaluate(holdout.answers, predictions, RdkitKeyer()), with_spectra


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Score library search on held-out timsTOF queries, for every --ppm x --aggregation combination."""
    start = time.time()
    index = LibraryIndex.load(cache_dir() / LIBRARY_INDEX)
    libs = args.query_lib or ["enveda-np-examples"]
    folds = args.fold or [0]
    refs = ParquetReferenceSource(
        data_dir() / "train.parquet", max_abs_ppm=MAX_ABS_PPM, structures=load_structures()
    ).references(libraries=libs)
    holdout = build_holdout(refs, folds, set(TEST_ADDUCTS), MIN_BASE_PEAK, args.max_queries)
    pool = load_pool(index, args.pubchemlite) if args.pool else None
    hidden_libs = libs + (args.hide_lib or [])
    print(
        f"folds {folds} {args.protocol}{' +pool' if pool else ''} queries {'+'.join(libs)} "
        f"hidden {'+'.join(hidden_libs)}: "
        f"{len(holdout.queries)} molecules, loaded in {time.time() - start:.0f} s"
    )
    for aggregation in args.aggregation or [LibrarySearchConfig().aggregation]:
        for ppm in args.ppm or [LibrarySearchConfig().ppm]:
            config = LibrarySearchConfig(
                ppm=ppm,
                cosine_floor=args.floor,
                aggregation=aggregation,
                similarity=args.similarity,
                mass_offset_ppm=args.mass_offset,
            )
            began = time.time()
            dump: list[dict] | None = [] if args.dump_features else None
            result, with_spectra = library_evaluation(
                index,
                holdout,
                config,
                args.protocol,
                hidden_libs,
                pool,
                args.frag_weight,
                args.analog_weight,
                dump,
                args.popularity_weight,
                load_external() if args.external else None,
                args.network_lam,
                args.fp_models,
                args.fp_weight,
                args.pool_ppm,
                args.pool_offset,
                prior_weights(args),
                args.pool_max,
                args,
                args.rank_depth,
            )
            elapsed = time.time() - began
            if dump is not None:
                out = Path(args.dump_features)
                out.parent.mkdir(parents=True, exist_ok=True)
                pl.DataFrame(dump, infer_schema_length=None).write_parquet(out)
                print(f"  wrote {len(dump)} candidate rows to {out}")
            known = result.subset(with_spectra)
            unknown = result.subset(set(holdout.answers) - with_spectra)
            by_fold = {f: result.subset({m for m, g in holdout.folds.items() if g == f}).mrr for f in folds}
            print(
                f"  {aggregation:13s} {ppm:4.0f} ppm: MRR {result.mrr:.4f} recall@25 {result.recall:.3f} | "
                f"with library spectra n={len(known.rr)} MRR {known.mrr:.4f} | none n={len(unknown.rr)} "
                f"MRR {unknown.mrr:.4f} | per fold {' '.join(f'{v:.3f}' for v in by_fold.values())} | "
                f"{elapsed / max(len(holdout.queries), 1):.3f} s/molecule"
            )
            if args.name:
                name = (
                    args.name
                    if len(args.aggregation or [1]) * len(args.ppm or [1]) == 1
                    else (f"{args.name}-{aggregation}-{ppm:g}ppm")
                )
                out = Path("runs") / f"{name}.json"
                out.parent.mkdir(exist_ok=True)
                record = {
                    "folds_evaluated": folds,
                    "protocol": args.protocol,
                    "query_libraries": libs,
                    "hidden_libraries": hidden_libs,
                    "config": asdict(config),
                    "pool": pool is not None,
                    "frag_weight": args.frag_weight,
                    "analog_weight": args.analog_weight,
                    "pubchemlite": args.pubchemlite,
                    "popularity_weight": args.popularity_weight,
                    "prior": asdict(prior_weights(args)),
                    "pool_max": args.pool_max,
                    "external": args.external,
                    "network_lam": args.network_lam,
                    "fp_models": str(args.fp_models) if args.fp_models else None,
                    "fp_weight": args.fp_weight,
                    "pool_ppm": args.pool_ppm,
                    "pool_offset": args.pool_offset,
                    "max_queries": args.max_queries,
                    "mrr": result.mrr,
                    "recall": result.recall,
                    "rr": result.rr,
                    "folds": holdout.folds,
                    "has_library_spectra": sorted(with_spectra),
                }
                out.write_text(json.dumps(record, indent=1))
    print(f"total {time.time() - start:.0f} s, peak RSS {peak_rss_gb():.1f} GB")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Apply the adoption rule to two saved evaluation runs on the same molecules."""
    current, candidate = (json.loads(Path(p).read_text()) for p in (args.current, args.candidate))
    if set(current["rr"]) != set(candidate["rr"]):
        print("REFUSED: the runs scored different molecules")
        return 1
    decision = adoption_rule(
        Evaluation(current["rr"], current["mrr"]),
        Evaluation(candidate["rr"], candidate["mrr"]),
        {m: int(f) for m, f in current["folds"].items()},
    )
    g = decision.overall
    folds = ", ".join(f"{f}: {v:+.4f}" for f, v in decision.per_fold.items())
    print(
        f"MRR {current['mrr']:.4f} -> {candidate['mrr']:.4f}; gain {g.mean_gain:+.4f} "
        f"(95% CI {g.ci_low:+.4f} to {g.ci_high:+.4f}, n={g.n}); per fold {folds}; "
        f"{'ADOPT' if decision.adopt else 'do not adopt'}"
    )
    return 0


def cmd_train_fingerprint(args: argparse.Namespace) -> int:
    """Train fingerprint models: one per excluded fold (for validation) and ``full`` (for predict)."""
    start = time.time()
    index = LibraryIndex.load(cache_dir() / LIBRARY_INDEX)
    data = fingerprint_model.training_data(index)
    del index
    print(
        f"{data.x.shape[0]} training spectra, {len(data.keys)} structures, {data.x.nnz} nonzeros "
        f"in {time.time() - start:.0f} s; peak RSS {peak_rss_gb():.1f} GB",
        flush=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    config = fingerprint_model.TrainConfig(
        epochs=args.epochs, hidden=tuple(args.hidden), synthetic_rate=args.synthetic_rate
    )
    for name in args.models:
        began = time.time()
        exclude = None if name == "full" else int(name)
        file = "full.npz" if exclude is None else f"fold{exclude}.npz"

        def checkpoint(epoch: int, model: fingerprint_model.FingerprintMLP, file: str = file) -> None:
            if epoch in (args.checkpoint or []) and epoch < args.epochs:
                (args.out / f"e{epoch}").mkdir(exist_ok=True)
                model.save(args.out / f"e{epoch}" / file)

        log = lambda line: print(line, flush=True)  # noqa: E731
        if args.trainer == "numpy":
            model = fingerprint_model.train(data, exclude, config, log=log, on_epoch=checkpoint)
        else:  # torch on cuda, mps or cpu; same model format
            from casmi.adapters import fingerprint_torch

            model = fingerprint_torch.train(data, exclude, config, log=log, on_epoch=checkpoint, device=args.trainer)
        model.save(args.out / file)
        print(f"model {name}: {time.time() - began:.0f} s", flush=True)
    print(f"total {time.time() - start:.0f} s, peak RSS {peak_rss_gb():.1f} GB")
    return 0


def cmd_train_ranker(args: argparse.Namespace) -> int:
    """Leave-one-fold-out LightGBM ranker on a feature dump; writes a run file for ``compare``.

    ``--run`` is the evaluation run that produced the dump: its molecules (including those with no
    candidate, which score 0) and folds define the comparison. ``--save`` trains on every fold and
    writes the models for ``predict``.
    """
    rows = pl.read_parquet(args.dump)
    run = json.loads(Path(args.run).read_text())
    start = time.time()
    drop = args.drop_feature or []
    scored = learned_ranker.cross_fold(rows, seeds=range(args.seeds), drop=drop, ties=args.rank_ties)
    rr = {m: 0.0 for m in run["rr"]} | learned_ranker.reciprocal_ranks(scored, "learned")
    mrr = float(np.mean(list(rr.values())))
    print(
        f"{len(run['rr'])} molecules, {rows.height} candidate rows: MRR {run['mrr']:.4f} -> {mrr:.4f} "
        f"(leave-one-fold-out, {time.time() - start:.0f} s)"
    )
    if args.name:
        out = Path("runs") / f"{args.name}.json"
        out.write_text(
            json.dumps(
                {
                    **run,
                    "ranker": "lightgbm",
                    "dump": str(args.dump),
                    "dropped": drop,
                    "ties": args.rank_ties,
                    "mrr": mrr,
                    "rr": rr,
                },
                indent=1,
            )
        )
        print(f"wrote {out}")
    if args.leader_tau is not None:
        pinned = learned_ranker.leader_safe(scored, "learned", args.leader_tau)
        rr_pin = {m: 0.0 for m in run["rr"]} | learned_ranker.reciprocal_ranks(pinned, "leader_safe")
        mrr_pin = float(np.mean(list(rr_pin.values())))
        print(f"  leader-safe tau {args.leader_tau}: MRR {mrr_pin:.4f}")
        if args.name:
            out = Path("runs") / f"{args.name}-leader.json"
            record = {**run, "ranker": "lightgbm+leader", "leader_tau": args.leader_tau, "mrr": mrr_pin, "rr": rr_pin}
            out.write_text(json.dumps(record, indent=1))
            print(f"wrote {out}")
    if args.save:
        learned_ranker.save(
            learned_ranker.train(
                learned_ranker.with_relative_features(rows, args.rank_ties), range(args.seeds), drop=drop
            ),
            args.save,
            ties=args.rank_ties,
        )
        print(f"saved models to {args.save}")
    return 0


def add_tier_arguments(p: argparse.ArgumentParser) -> None:
    """PubChem tier options (with --pool)."""
    p.add_argument("--tier", type=Path, help="PubChem tier folder: add its best-documented structures (with --pool)")
    p.add_argument("--tier-top-n", type=int, default=TierConfig().top_n, help="tier candidates per molecule")
    p.add_argument(
        "--tier-fp-top-n",
        type=int,
        default=0,
        help="also the fingerprint model's best tier rows outside the documentation shortlist (0 = off)",
    )
    p.add_argument(
        "--rank-depth",
        type=int,
        help="candidates per molecule that reach the ranker, and the fragment / fingerprint scoring depth "
        "(default 200, 100, 200 as the shipped rankers were trained)",
    )


def add_search_arguments(p: argparse.ArgumentParser) -> None:
    """Library-search options shared by ``predict`` and ``evaluate``."""
    default = LibrarySearchConfig()
    p.add_argument("--ppm", type=float, default=default.ppm, help="neutral-mass window (ppm)")
    p.add_argument("--floor", type=float, default=default.cosine_floor, help="cosine floor")
    p.add_argument("--aggregation", choices=AGGREGATIONS, default=default.aggregation)
    p.add_argument("--similarity", choices=SIMILARITIES, default=default.similarity)
    p.add_argument("--frag-weight", type=float, default=0.0, help="fragment explanation weight (pool; 0 = off)")
    p.add_argument("--mass-offset", type=float, default=0.0, help="instrument precursor offset (ppm)")
    p.add_argument("--analog-weight", type=float, default=0.0, help="analogue propagation weight (pool; 0 = off)")
    p.add_argument("--pubchemlite", action="store_true", help="add PubChemLite candidates and popularity (pool)")
    p.add_argument("--popularity-weight", type=float, default=0.0, help="PubChemLite popularity prior weight (A8)")
    p.add_argument(
        "--prior",
        action="append",
        metavar="NAME=WEIGHT",
        help="override one pool prior weight (PriorWeights field, e.g. annotation=0); repeatable",
    )
    p.add_argument("--external", action="store_true", help="also search the external library index (A9)")
    p.add_argument("--network-lam", type=float, default=0.0, help="in-batch molecular network weight (A10; 0 = off)")
    p.add_argument("--fp-model", type=Path, help="fingerprint model .npz (A5)")
    p.add_argument("--fp-weight", type=float, default=0.0, help="fingerprint model weight (A5; 0 = off)")
    p.add_argument("--pool", action="store_true", help="add COCONUT + training pool retrieval (tiered merge)")
    p.add_argument("--pool-ppm", type=float, help="pool window (ppm; default: --ppm)")
    p.add_argument(
        "--pool-max",
        type=int,
        default=PoolRetrievalConfig().max_candidates,
        help="pool candidates kept, best prior first, before rescoring",
    )
    p.add_argument("--pool-offset", type=float, help="pool precursor offset (ppm; default: --mass-offset)")
    p.add_argument("--ranker", type=Path, help="LightGBM models from train-ranker --save (with --pool)")
    add_tier_arguments(p)
    p.add_argument("--leader-tau", type=float, help="pin a library match with cosine >= this at rank 1 (with --pool)")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to a command."""
    parser = argparse.ArgumentParser(prog="casmi")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check-submission", help="validate a submission CSV")
    p.add_argument("path")
    p.add_argument("--test", help="test parquet (default: $CASMI_DATA/test.parquet)")
    p.set_defaults(func=cmd_check_submission)

    p = sub.add_parser("predict", help="write a submission for the test file")
    p.add_argument("--out", default="submissions/submission.csv")
    p.add_argument(
        "--variant",
        action="append",
        help="also write OUT_NAME.csv finished as name[:tau=X][:tail=W][:feat=F][:lam=L] (repeatable)",
    )
    add_search_arguments(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("build-key-cache", help="metric key, formula and mass of every training SMILES")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_build_key_cache)

    p = sub.add_parser("build-coconut-cache", help="metric key, formula and mass of every COCONUT structure")
    p.add_argument("--csv", type=Path, default=COCONUT_CSV)
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_build_coconut_cache)

    p = sub.add_parser("build-external-index", help="index a MassBank release's permissive MS2 records (A9)")
    p.add_argument("--msp", type=Path, default=MASSBANK_MSP)
    p.add_argument("--json", type=Path, default=MASSBANK_JSON)
    p.add_argument("--library", default="massbank-2026.11")
    p.set_defaults(func=cmd_build_external_index)

    p = sub.add_parser("holdout-stats", help="size of a held-out fold")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--library", action="append", help="restrict to an ingest_lib (repeatable)")
    p.add_argument("--max-ppm", type=float, default=None)
    p.set_defaults(func=cmd_holdout_stats)

    p = sub.add_parser("build-library-index", help="clean and index every training spectrum")
    p.set_defaults(func=cmd_build_library_index)

    p = sub.add_parser("evaluate", help="score library search on held-out timsTOF queries")
    p.add_argument("--fold", type=int, action="append", help="held-out fold (repeatable; default 0)")
    p.add_argument("--query-lib", action="append", help="library the queries come from (repeatable)")
    p.add_argument(
        "--protocol",
        choices=["class1", "disjoint", "outside"],
        default="class1",
        help="class1 hides only the query libraries' spectra of the fold; disjoint hides the fold's structures; "
        "outside also removes the fold's answers from the pool (only the PubChem tier can propose them)",
    )
    p.add_argument(
        "--hide-lib", action="append", help="also hide this library's spectra of the fold (class1; repeatable)"
    )
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--name", help="save per-molecule scores to runs/NAME.json (NAME-AGG-PPMppm.json for a grid)")
    p.add_argument("--ppm", type=float, action="append", help="neutral-mass window (repeatable; default 10)")
    p.add_argument("--aggregation", choices=AGGREGATIONS, action="append", help="repeatable; default max")
    p.add_argument("--floor", type=float, default=LibrarySearchConfig().cosine_floor, help="cosine floor")
    p.add_argument("--pool", action="store_true", help="add COCONUT + training pool retrieval (tiered merge)")
    p.add_argument("--pool-ppm", type=float, help="pool window (ppm; default: --ppm)")
    p.add_argument(
        "--pool-max",
        type=int,
        default=PoolRetrievalConfig().max_candidates,
        help="pool candidates kept, best prior first, before rescoring",
    )
    p.add_argument("--pool-offset", type=float, help="pool precursor offset (ppm; default: --mass-offset)")
    p.add_argument("--similarity", choices=SIMILARITIES, default="cosine")
    p.add_argument("--dump-features", help="write every merged candidate's features and label to this parquet")
    p.add_argument("--frag-weight", type=float, default=0.0, help="fragment explanation weight (pool; 0 = off)")
    p.add_argument("--mass-offset", type=float, default=0.0, help="instrument precursor offset (ppm)")
    p.add_argument("--analog-weight", type=float, default=0.0, help="analogue propagation weight (pool; 0 = off)")
    p.add_argument("--pubchemlite", action="store_true", help="add PubChemLite candidates and popularity (pool)")
    p.add_argument("--popularity-weight", type=float, default=0.0, help="PubChemLite popularity prior weight (A8)")
    p.add_argument(
        "--prior",
        action="append",
        metavar="NAME=WEIGHT",
        help="override one pool prior weight (PriorWeights field, e.g. annotation=0); repeatable",
    )
    p.add_argument("--external", action="store_true", help="also search the external library index (A9)")
    p.add_argument("--network-lam", type=float, default=0.0, help="in-batch molecular network weight (A10; 0 = off)")
    p.add_argument("--fp-models", type=Path, help="directory of fold{F}.npz fingerprint models (A5)")
    add_tier_arguments(p)
    p.add_argument("--fp-weight", type=float, default=0.0, help="fingerprint model weight (A5; 0 = off)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("train-ranker", help="leave-one-fold-out LightGBM ranker on a feature dump")
    p.add_argument("--dump", required=True, help="parquet from evaluate --dump-features")
    p.add_argument("--run", required=True, help="the evaluate run (runs/NAME.json) that wrote the dump")
    p.add_argument("--name", help="save per-molecule scores to runs/NAME.json")
    p.add_argument("--save", help="train on every fold and write the models to this directory")
    p.add_argument("--drop-feature", action="append", help="leave this base feature out (repeatable; ablations)")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--leader-tau", type=float, help="also score the leader-safe rule (A7) at this cosine")
    p.add_argument(
        "--rank-ties",
        choices=list(learned_ranker.TIES),
        default="min",
        help="rank features: min gives ties one rank; ordinal (rankers before 2026-11-19) breaks them by score order",
    )
    p.set_defaults(func=cmd_train_ranker)

    p = sub.add_parser("train-fingerprint", help="train the spectrum-to-fingerprint MLP (A5) on the library index")
    p.add_argument("--out", type=Path, required=True, help="directory for fold{F}.npz and full.npz")
    p.add_argument("--models", nargs="+", default=["0", "1", "2", "3", "4", "full"], help="folds to exclude, or full")
    p.add_argument("--epochs", type=int, default=fingerprint_model.TrainConfig().epochs)
    p.add_argument("--checkpoint", type=int, action="append", help="also save the models after this epoch in eN/")
    p.add_argument("--hidden", type=int, nargs="+", default=list(fingerprint_model.TrainConfig().hidden))
    p.add_argument("--synthetic-rate", type=float, default=fingerprint_model.TrainConfig().synthetic_rate)
    p.add_argument(
        "--trainer",
        default="numpy",
        choices=["numpy", "auto", "cuda", "mps", "cpu"],
        help="numpy (reference, CPU) or torch on a device; auto picks cuda, then mps, then cpu",
    )
    p.set_defaults(func=cmd_train_fingerprint)

    p = sub.add_parser("compare", help="adoption rule on two saved runs")
    p.add_argument("current")
    p.add_argument("candidate")
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
