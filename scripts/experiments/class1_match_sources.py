"""Where do class-1 library-search hits come from?

For each held-out molecule (class1 protocol): the best cosine of a reference of the correct structure,
the library that reference comes from, and the best cosine of any wrong structure in the mass window.

Usage: .venv/bin/python scripts/experiments/class1_match_sources.py --fold 0 [--hide-lib enveda-180]
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from casmi.adapters.library_index import LibraryIndex
from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.application.evaluate import build_holdout
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.peaks import clean_peaks, cosine_many
from casmi.interfaces.cli import LIBRARY_INDEX, MAX_ABS_PPM, MIN_BASE_PEAK, cache_dir, data_dir, load_structures


def main() -> None:
    """Print per-library counts and cosine quantiles for correct and wrong best matches."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--query-lib", default="enveda-np-examples")
    parser.add_argument("--hide-lib", action="append", default=[])
    parser.add_argument("--ppm", type=float, default=10.0)
    args = parser.parse_args()

    index = LibraryIndex.load(cache_dir() / LIBRARY_INDEX)
    refs = ParquetReferenceSource(
        data_dir() / "train.parquet", max_abs_ppm=MAX_ABS_PPM, structures=load_structures()
    ).references(libraries=[args.query_lib])
    holdout = build_holdout(refs, [args.fold], set(TEST_ADDUCTS), MIN_BASE_PEAK)
    allowed = index.mask_excluding([args.query_lib, *args.hide_lib], [args.fold])
    key_to_sid = {k: i for i, k in enumerate(index.keys)}

    sources: Counter[str] = Counter()
    right, wrong = [], []
    for query in holdout.queries:
        answer = key_to_sid.get(query.molecule_id)
        best_right, best_right_lib, best_wrong = 0.0, "none", 0.0
        for s in query.spectra:
            mass = TEST_ADDUCTS[s.adduct].neutral_mass(s.precursor_mz)
            start, stop = index.window(s.ionization_mode, mass, args.ppm)
            ids = np.arange(start, stop)[allowed[start:stop]]
            if ids.size == 0:
                continue
            q = clean_peaks(s.mz, s.intensity, s.precursor_mz, index.cleaning)
            mz, inten, owner = index.peaks_of(ids)
            scores, _ = cosine_many(*q, mz, inten, owner, ids.size)
            is_right = index.spec_structure[ids] == answer
            if is_right.any():
                pos = np.flatnonzero(is_right)[np.argmax(scores[is_right])]
                if scores[pos] > best_right:
                    best_right, best_right_lib = float(scores[pos]), index.libraries[index.spec_library[ids[pos]]]
            if (~is_right).any():
                best_wrong = max(best_wrong, float(scores[~is_right].max()))
        sources[best_right_lib] += 1
        right.append(best_right)
        wrong.append(best_wrong)

    print(f"fold {args.fold}, queries from {args.query_lib}, hidden also: {args.hide_lib or 'none'}")
    print(f"{len(right)} molecules; library of the best correct reference: {dict(sources.most_common())}")
    for name, values in (("best correct cosine", right), ("best wrong cosine", wrong)):
        q = np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
        print(f"{name}: p10 {q[0]:.3f} p25 {q[1]:.3f} median {q[2]:.3f} p75 {q[3]:.3f} p90 {q[4]:.3f}")
    print(f"correct beats wrong: {np.mean(np.array(right) > np.array(wrong)):.3f}")


if __name__ == "__main__":
    main()
