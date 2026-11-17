"""In-batch molecular network rerank (A10): related test molecules lift each other's related candidates.

The test molecules come from natural-product panels, so several share a scaffold. Two molecules are
linked when any pair of their spectra (same ionisation mode) reaches a modified cosine of at least
``tau`` with at least ``min_peaks`` matched peaks; the modified cosine is the larger of the plain
cosine and the cosine with one spectrum shifted by the precursor difference. A candidate of a linked
molecule then gains ``w ** power x Tanimoto`` to the top ``top_k`` candidates of the neighbour (best
over neighbours). Within each molecule with neighbours, the new order is
z(-log rank) + ``lam`` x z(neighbour score); molecules without neighbours keep their lists.

No answer is used: only the queries' spectra and every molecule's own ranked candidates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
from rdkit import DataStructs

from casmi.adapters.analogs import fingerprint
from casmi.domain.candidates import Candidate
from casmi.domain.peaks import CleaningConfig, clean_peaks, cosine_many
from casmi.domain.spectrum import MoleculeQuery


def links(
    queries: Sequence[MoleculeQuery], tau: float = 0.6, min_peaks: int = 6, cleaning: CleaningConfig | None = None
) -> dict[str, dict[str, float]]:
    """Best modified cosine between linked molecules (symmetric), for pairs at or above ``tau``."""
    cleaning = cleaning or CleaningConfig()
    rows = []  # (molecule, mode, precursor, mz, intensity)
    for q in queries:
        for s in q.spectra:
            mz, inten = clean_peaks(s.mz, s.intensity, s.precursor_mz, cleaning)
            if mz.size >= min_peaks:
                rows.append((q.molecule_id, s.ionization_mode, s.precursor_mz, mz, inten))
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for mode in {r[1] for r in rows}:
        group = [r for r in rows if r[1] == mode]
        if len(group) < 2:
            continue
        mz_all = np.concatenate([r[3] for r in group])
        int_all = np.concatenate([r[4] for r in group])
        owner = np.repeat(np.arange(len(group)), [r[3].size for r in group])
        precursors = np.array([r[2] for r in group])
        molecules = [r[0] for r in group]
        for mol, _, prec, mz, inten in group:
            direct, n_direct = cosine_many(mz, inten, mz_all, int_all, owner, len(group))
            shifted, n_shifted = cosine_many(mz, inten, mz_all + (prec - precursors)[owner], int_all, owner, len(group))
            best = np.where(shifted > direct, shifted, direct)
            matched = np.where(shifted > direct, n_shifted, n_direct)
            for j in np.nonzero((best >= tau) & (matched >= min_peaks))[0]:
                other = molecules[j]
                if other != mol and best[j] > out[mol].get(other, 0.0):
                    out[mol][other] = out[other][mol] = float(best[j])
    return dict(out)


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def rerank(
    ranked: Mapping[str, list[Candidate]],
    neighbours: Mapping[str, Mapping[str, float]],
    lam: float = 0.35,
    power: float = 4.0,
    top_k: int = 5,
) -> dict[str, list[Candidate]]:
    """New order for every molecule with neighbours; others unchanged. Lists must be best first."""
    tops = {}
    for m, cands in ranked.items():
        tops[m] = [fp for fp in (fingerprint(c.smiles) for c in cands[:top_k]) if fp is not None]
    out = dict(ranked)
    for m, cands in ranked.items():
        linked = [(tops.get(n, []), w) for n, w in neighbours.get(m, {}).items() if tops.get(n)]
        if not linked or len(cands) < 2:
            continue
        gains = np.zeros(len(cands))
        for i, c in enumerate(cands):
            fp = fingerprint(c.smiles)
            if fp is None:
                continue
            gains[i] = max(w**power * max(DataStructs.BulkTanimotoSimilarity(fp, fps)) for fps, w in linked)
        position = -np.log(np.arange(1, len(cands) + 1))
        score = _z(position) + lam * _z(gains)
        order = np.argsort(-score, kind="stable")
        out[m] = [cands[i] for i in order]
    return out
