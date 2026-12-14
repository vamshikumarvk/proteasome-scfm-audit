"""Run the model once, cache activations, never touch the GPU again.

Probe search over layers x hyperparameters is thousands of fits; doing it on cached
activations instead of re-running the backbone is what makes this fit a T4 session.
"""
from __future__ import annotations

import numpy as np
import torch

from ..data.interface import CellBatch
from .backbone import Backbone, Point
from .hooks import HookManager


def _pool(t: torch.Tensor, pad_mask: torch.Tensor, how: str) -> torch.Tensor:
    if how == "cls":
        return t[:, 0]
    m = pad_mask.unsqueeze(-1).to(t.dtype)
    return (t * m).sum(1) / m.sum(1).clamp(min=1)


@torch.no_grad()
def extract(backbone: Backbone, batch: CellBatch, points: list[Point],
            device: str = "cpu", batch_size: int = 8, pooling: str = "mean",
            keep_tokens: bool = False) -> dict[Point, np.ndarray]:
    """Returns {point: (n_cells, hidden)} pooled, or (n_cells, seq, hidden) if
    keep_tokens (needed for patching, memory-hungry -- slice the batch first)."""
    backbone.eval().to(device)
    out: dict[Point, list[np.ndarray]] = {p: [] for p in points}
    for i in range(0, len(batch), batch_size):
        sub = batch.select(np.arange(i, min(i + batch_size, len(batch))))
        tok = backbone.tokenize(sub, device=device)
        with HookManager(backbone).capture(*points) as hm:
            backbone(**tok.inputs, pad_mask=tok.pad_mask)
            for p in points:
                t = hm.cache[p]
                v = t if keep_tokens else _pool(t, tok.pad_mask.cpu(), pooling)
                out[p].append(v.float().numpy())
    return {p: np.concatenate(v, axis=0) for p, v in out.items()}
