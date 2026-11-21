"""Torch trainer for the A5 fingerprint MLP: the numpy trainer's model on a GPU (CUDA or Apple MPS) or CPU.

It reproduces ``fingerprint_model.train`` step for step: the same He initialisation (copied from
``FingerprintMLP.init``), the same sampler (``fingerprint_model.Sampler``, same seed: identical first epoch; later
epochs differ because the numpy trainer also draws its dropout masks from that generator), inverted
dropout, the loss summed over bits and averaged over the batch, and Adam with L2 weight decay on every parameter
(``torch.optim.Adam(weight_decay=...)`` is exactly the numpy update). Only the dropout masks differ, because they
come from torch's generator. The result is a ``FingerprintMLP``, so scoring and the saved ``.npz`` format are
unchanged and a model trained here runs in the CPU-only scorer.

torch is optional: the package imports without it, and this module raises ImportError only when used.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from casmi.adapters.fingerprint_model import FingerprintMLP, Sampler, TrainConfig, TrainingData


def pick_device(name: str = "auto") -> str:
    """``cuda`` if available, else ``mps``, else ``cpu``; or ``name`` itself when it is not ``auto``."""
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(
    data: TrainingData,
    exclude_fold: int | None,
    config: TrainConfig = TrainConfig(),  # noqa: B008 (frozen dataclass, as in fingerprint_model)
    log=print,
    on_epoch: Callable[[int, FingerprintMLP], None] | None = None,
    device: str = "auto",
) -> FingerprintMLP:
    """Train like ``fingerprint_model.train`` on ``device``; returns the weights as a ``FingerprintMLP``.

    ``on_epoch(n, model)`` receives a CPU copy of the weights after epoch ``n``. With a fold excluded, each epoch
    also logs the held-out loss on the same fixed sample as the numpy trainer.
    """
    import torch
    from torch import nn

    dev = torch.device(pick_device(device))
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    sampler = Sampler(data, exclude_fold, config)
    start = FingerprintMLP.init(data.x.shape[1], config.hidden, config.seed)
    linears = []
    for w, b in zip(start.w, start.b, strict=True):
        layer = nn.Linear(w.shape[0], w.shape[1])
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(w.T.copy()))
            layer.bias.copy_(torch.from_numpy(b))
        linears.append(layer)
    parts: list[nn.Module] = []
    for layer in linears[:-1]:
        parts += [layer, nn.ReLU(), nn.Dropout(config.dropout)]
    net = nn.Sequential(*parts, linears[-1]).to(dev)
    opt = torch.optim.Adam(
        net.parameters(), lr=config.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=config.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    val = sampler.held_out()
    if val is not None and val.size:
        xv, yv = (torch.from_numpy(a).to(dev) for a in sampler.batch(val))

    def weights() -> FingerprintMLP:
        return FingerprintMLP(
            [lin.weight.detach().cpu().numpy().T.copy() for lin in linears],
            [lin.bias.detach().cpu().numpy().copy() for lin in linears],
        )

    for epoch in range(config.epochs):
        began = time.time()
        net.train()
        picks = sampler.epoch(rng)
        total, elements = torch.zeros((), device=dev), 0
        for lo in range(0, picks.size, config.batch):
            x, y = (torch.from_numpy(a).to(dev) for a in sampler.batch(picks[lo : lo + config.batch]))
            loss = loss_fn(net(x), y)
            opt.zero_grad(set_to_none=True)
            (loss / x.shape[0]).backward()
            opt.step()
            total += loss.detach()  # summed on the device: no sync per batch
            elements += y.numel()
        line = f"  epoch {epoch + 1}/{config.epochs}: {picks.size} spectra, loss {float(total) / max(elements, 1):.5f}"
        if val is not None and val.size:
            net.eval()
            with torch.no_grad():
                line += f", held-out loss {float(loss_fn(net(xv), yv)) / yv.numel():.5f}"
        log(f"{line}, {time.time() - began:.0f} s ({dev.type})")
        if on_epoch is not None:
            on_epoch(epoch + 1, weights())
    return weights()
