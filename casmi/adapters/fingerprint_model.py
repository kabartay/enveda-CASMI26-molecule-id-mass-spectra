"""Spectrum-to-fingerprint model (A5): an MLP predicts a candidate's Morgan bits from the spectrum.

Inputs are ``casmi.domain.binning`` features; targets are Morgan radius-2, 2048-bit fingerprints of
the labelled structure. The network (two hidden ReLU layers with dropout) is trained with Adam on the
mean binary cross-entropy, in plain numpy so that the same code trains on a Kaggle CPU kernel, runs in
the tests and scores candidates in the submission notebook without torch.

A molecule's prediction is the mean of its spectra's logits z. A candidate with fingerprint bits y
then scores sum(z[y == 1]): the Bernoulli log-likelihood of y up to a constant shared by every
candidate of the molecule (the exact Bayes score of the public "f . z" rankers).

Training samples one spectrum per structure per epoch (structure-balanced); structures that only the
synthetic enveda-180 library holds are kept with probability ``synthetic_rate`` per epoch, because the
test molecules are natural products.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix

from casmi.adapters.library_index import MODES, LibraryIndex
from casmi.domain.adducts import TEST_ADDUCTS
from casmi.domain.binning import BinningConfig, spectrum_features
from casmi.domain.candidates import Candidate
from casmi.domain.folds import fold_of
from casmi.domain.spectrum import MoleculeQuery

N_BITS = 2048
VAL_SPECTRA = 5000
"""Held-out spectra scored after every epoch when a fold is excluded."""
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)


def morgan_bits(smiles: str) -> np.ndarray | None:
    """Indices of the on bits of the Morgan radius-2, 2048-bit fingerprint, or ``None``."""
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else np.array(list(_MORGAN.GetFingerprint(mol).GetOnBits()), dtype=np.int64)


@dataclass
class TrainingData:
    """Featurised training spectra (CSR rows) with their structure and the structures' fingerprints."""

    x: csr_matrix
    structure: np.ndarray
    keys: list[str]
    fingerprints: np.ndarray  # packed bits, one row per structure
    synthetic_only: np.ndarray  # per structure


def training_data(index: LibraryIndex, binning: BinningConfig = BinningConfig()) -> TrainingData:  # noqa: B008
    """Features of every indexed spectrum with a test adduct and a structure whose SMILES parses.

    The index stores cleaned sqrt intensities; squaring restores linear relative intensities. The
    precursor m/z is the labelled structure's ion m/z (within a few ppm of the measured one).
    """
    fps = np.zeros((len(index.keys), N_BITS // 8), dtype=np.uint8)
    parsed = np.zeros(len(index.keys), dtype=bool)
    for sid, smiles in enumerate(index.smiles):
        bits = morgan_bits(smiles)
        if bits is not None:
            row = np.zeros(N_BITS, dtype=np.uint8)
            row[bits] = 1
            fps[sid] = np.packbits(row)
            parsed[sid] = True
    libs_of: list[set[int]] = [set() for _ in index.keys]
    for sid, lib in zip(index.spec_structure.tolist(), index.spec_library.tolist(), strict=True):
        libs_of[sid].add(lib)
    synthetic = {i for i, name in enumerate(index.libraries) if name == "enveda-180"}
    synthetic_only = np.array([bool(s) and s <= synthetic for s in libs_of])

    rows_idx, rows_val, indptr, structure = [], [], [0], []
    for mode in MODES:
        start, stop = index.mode_bounds.get(mode, (0, 0))
        for sp in range(start, stop):
            adduct = index.adducts[index.spec_adduct[sp]]
            sid = int(index.spec_structure[sp])
            mass = index.structure_mass[sid]
            if adduct not in TEST_ADDUCTS or not parsed[sid] or not np.isfinite(mass):
                continue
            lo, hi = index.peak_offsets[sp], index.peak_offsets[sp + 1]
            mz = index.peak_mz[lo:hi]
            inten = index.peak_intensity[lo:hi].astype(np.float64) ** 2
            idx, val = spectrum_features(mz, inten, TEST_ADDUCTS[adduct].ion_mz(mass), mode, adduct, binning)
            rows_idx.append(idx)
            rows_val.append(val)
            indptr.append(indptr[-1] + idx.size)
            structure.append(sid)
    x = csr_matrix(
        (np.concatenate(rows_val).astype(np.float32), np.concatenate(rows_idx), np.array(indptr)),
        shape=(len(structure), binning.size),
    )
    return TrainingData(x, np.array(structure), list(index.keys), fps, synthetic_only)


@dataclass
class FingerprintMLP:
    """Weights of the network; ``logits`` is the inference path."""

    w: list[np.ndarray]
    b: list[np.ndarray]
    binning: BinningConfig = field(default_factory=BinningConfig)

    @classmethod
    def init(cls, n_in: int, hidden: tuple[int, ...] = (1024, 1024), seed: int = 0) -> FingerprintMLP:
        """He-initialised weights for ``n_in`` -> hidden -> ``N_BITS``."""
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, N_BITS]
        w = [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32) for a, b in pairwise(sizes)]
        b = [np.zeros(s, dtype=np.float32) for s in sizes[1:]]
        b[-1][:] = -3.0  # fingerprints are sparse: start near the base rate
        return cls(w, b)

    def logits(self, x: np.ndarray) -> np.ndarray:
        """Logits for a dense batch ``x`` (n, n_in)."""
        h = x
        for w, b in zip(self.w[:-1], self.b[:-1], strict=True):
            h = np.maximum(h @ w + b, 0.0)
        return h @ self.w[-1] + self.b[-1]

    def molecule_logits(self, query: MoleculeQuery) -> np.ndarray | None:
        """Mean logits over the query's spectra, or ``None`` without spectra."""
        rows = []
        for s in query.spectra:
            idx, val = spectrum_features(s.mz, s.intensity, s.precursor_mz, s.ionization_mode, s.adduct, self.binning)
            row = np.zeros(self.binning.size, dtype=np.float32)
            row[idx] = val
            rows.append(row)
        return self.logits(np.stack(rows)).mean(axis=0) if rows else None

    def save(self, path: str | Path) -> None:
        """Write the weights to an ``.npz`` file."""
        arrays = {f"w{i}": w for i, w in enumerate(self.w)} | {f"b{i}": b for i, b in enumerate(self.b)}
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> FingerprintMLP:
        """Weights written by ``save`` (pickle disabled)."""
        with np.load(path, allow_pickle=False) as z:
            n = len([k for k in z.files if k.startswith("w")])
            return cls([z[f"w{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)])


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Optimisation settings."""

    epochs: int = 30
    batch: int = 512
    lr: float = 1e-3
    dropout: float = 0.2
    weight_decay: float = 1e-5
    synthetic_rate: float = 0.2
    hidden: tuple[int, ...] = (1024, 1024)
    seed: int = 0


def _bce(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


class Sampler:
    """Which spectra a model trains on: the structures outside ``exclude_fold``, one spectrum each per epoch.

    Shared by the numpy and torch trainers so both see the same samples for the same seed. Structures that only
    enveda-180 holds are kept with probability ``config.synthetic_rate`` per epoch.
    """

    def __init__(self, data: TrainingData, exclude_fold: int | None, config: TrainConfig) -> None:
        self.data, self.exclude_fold, self.config = data, exclude_fold, config
        self.keep = np.ones(len(data.keys), dtype=bool)
        if exclude_fold is not None:
            self.keep = np.array([fold_of(k) != exclude_fold for k in data.keys])
        rows = np.nonzero(self.keep[data.structure])[0]
        self.order = rows[np.argsort(data.structure[rows], kind="stable")]
        self.sids, self.starts, self.counts = np.unique(
            data.structure[self.order], return_index=True, return_counts=True
        )

    def epoch(self, rng: np.random.Generator) -> np.ndarray:
        """Shuffled spectrum rows of one epoch (draws from ``rng`` in a fixed order)."""
        synthetic = self.data.synthetic_only[self.sids]
        take = rng.random(self.sids.size) >= np.where(synthetic, 1.0 - self.config.synthetic_rate, 0.0)
        picks = self.order[self.starts[take] + (rng.random(take.sum()) * self.counts[take]).astype(np.int64)]
        rng.shuffle(picks)
        return picks

    def held_out(self) -> np.ndarray | None:
        """Up to ``VAL_SPECTRA`` spectra of the excluded fold's non-synthetic structures (own generator)."""
        if self.exclude_fold is None:
            return None
        d = self.data
        held = np.nonzero(~self.keep[d.structure] & ~d.synthetic_only[d.structure])[0]
        return np.sort(np.random.default_rng(self.config.seed + 1).permutation(held)[:VAL_SPECTRA])

    def batch(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Dense features and fingerprint bits of spectrum ``rows``."""
        d = self.data
        y = np.unpackbits(d.fingerprints[d.structure[rows]], axis=1)[:, :N_BITS].astype(np.float32)
        return d.x[rows].toarray(), y


def train(
    data: TrainingData,
    exclude_fold: int | None,
    config: TrainConfig = TrainConfig(),
    log=print,
    on_epoch: Callable[[int, FingerprintMLP], None] | None = None,
) -> FingerprintMLP:
    """Train on every structure outside ``exclude_fold`` (``None``: all structures).

    ``on_epoch(n, model)`` runs after epoch ``n`` (1-based), e.g. to save checkpoints. With a fold excluded, each
    epoch also logs the loss on up to ``VAL_SPECTRA`` of its spectra (non-synthetic structures, fixed sample, no
    dropout): the held-out curve that shows overfitting, which the training loss cannot.
    """
    rng = np.random.default_rng(config.seed)
    sampler = Sampler(data, exclude_fold, config)
    val = sampler.held_out()
    if val is not None:
        x_val, y_val = sampler.batch(val)
    model = FingerprintMLP.init(data.x.shape[1], config.hidden, config.seed)
    params = [*model.w, *model.b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(config.epochs):
        began = time.time()
        picks = sampler.epoch(rng)
        losses = []
        for lo in range(0, picks.size, config.batch):
            x, y = sampler.batch(picks[lo : lo + config.batch])
            grads, loss = _gradients(model, x, y, config.dropout, rng)
            losses.append(loss)
            step += 1
            for p, g, mi, vi in zip(params, grads, m, v, strict=True):
                g += config.weight_decay * p
                mi *= 0.9
                mi += 0.1 * g
                vi *= 0.999
                vi += 0.001 * g * g
                p -= config.lr * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
        log(
            f"  epoch {epoch + 1}/{config.epochs}: {picks.size} spectra, "
            f"loss {np.mean(losses):.5f}"
            + (f", held-out loss {_bce(model.logits(x_val), y_val):.5f}" if val is not None and val.size else "")
            + f", {time.time() - began:.0f} s"
        )
        if on_epoch is not None:
            on_epoch(epoch + 1, model)
    return model


def _gradients(
    model: FingerprintMLP, x: np.ndarray, y: np.ndarray, dropout: float, rng: np.random.Generator
) -> tuple[list[np.ndarray], float]:
    """Gradients of the mean BCE (summed over bits, averaged over the batch) for weights then biases."""
    acts, masks = [x], []
    h = x
    for w, b in zip(model.w[:-1], model.b[:-1], strict=True):
        h = np.maximum(h @ w + b, 0.0)
        mask = (rng.random(h.shape) >= dropout).astype(np.float32) / (1.0 - dropout)
        h = h * mask
        acts.append(h)
        masks.append(mask)
    z = h @ model.w[-1] + model.b[-1]
    loss = _bce(z, y)
    n = x.shape[0]
    dz = (1.0 / (1.0 + np.exp(-z)) - y) / n
    gw, gb = [], []
    grad = dz
    for layer in range(len(model.w) - 1, -1, -1):
        gw.append(acts[layer].T @ grad)
        gb.append(grad.sum(axis=0))
        if layer > 0:
            grad = (grad @ model.w[layer].T) * masks[layer - 1] * (acts[layer] > 0)
    return [*gw[::-1], *gb[::-1]], loss


class FingerprintSelector:
    """``StructureScorer`` with the A5 model: the molecule's logits summed over each structure's Morgan bits (fp_ll).

    The logits are computed once per query, so scoring a mass window of thousands of structures costs only the
    fingerprints (about 0.5 s per molecule for a 5,400-row PubChem window).
    """

    def __init__(self, model: FingerprintMLP) -> None:
        self.model = model

    def scores(self, query: MoleculeQuery, smiles: Sequence[str]) -> list[float]:
        """fp_ll per SMILES; ``-inf`` when the SMILES does not parse or the query has no spectra."""
        z = self.model.molecule_logits(query)
        if z is None:
            return [-math.inf] * len(smiles)
        out = []
        for s in smiles:
            bits = morgan_bits(s)
            out.append(float(z[bits].sum()) if bits is not None else -math.inf)
        return out


class FingerprintScorer:
    """``CandidateRanker`` that adds the model's log-likelihood to pool candidates.

    ``fp_ll`` (sum of the molecule's logits over the candidate's on bits) is set on the best ``top_n``
    pool candidates; their score gains ``weight`` x the z-score of ``fp_ll`` within the molecule.
    """

    def __init__(self, model: FingerprintMLP, weight: float = 1.0, top_n: int = 200) -> None:
        self.model = model
        self.weight = weight
        self.top_n = top_n

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates; the best pool candidates rescored."""
        z = self.model.molecule_logits(query)
        if z is None:
            return candidates
        pool = sorted((i for i, c in enumerate(candidates) if c.source == "pool"), key=lambda i: -candidates[i].score)
        pool = pool[: self.top_n]
        ll = {}
        for i in pool:
            bits = morgan_bits(candidates[i].smiles)
            if bits is not None:
                ll[i] = float(z[bits].sum())
        if not ll:
            return candidates
        values = np.array(list(ll.values()))
        sd = values.std()
        out = list(candidates)
        for i, value in ll.items():
            c = candidates[i]
            zscore = (value - values.mean()) / sd if sd > 1e-12 else 0.0
            out[i] = replace(c, score=c.score + self.weight * zscore, features={**c.features, "fp_ll": value})
        return out
