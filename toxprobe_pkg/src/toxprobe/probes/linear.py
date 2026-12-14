"""Linear probes. Deliberately low capacity: a probe that can fit anything tells you
nothing about what the model represents. Same regularization for every layer and every
baseline, so the layer sweep measures the model and not the tuning."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ProbeFit:
    weight: np.ndarray       # (d,) the direction used for steering
    bias: float
    mu: np.ndarray
    sigma: np.ndarray
    history: list[float]

    def decision(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sigma
        return Z @ self.weight + self.bias

    @property
    def direction(self) -> np.ndarray:
        """Unit vector in the ORIGINAL activation space (undoing standardization), which
        is the space the steering hook adds into."""
        w = self.weight / self.sigma
        return w / (np.linalg.norm(w) + 1e-12)


def fit_linear_probe(X: np.ndarray, y: np.ndarray, l2: float = 1.0, epochs: int = 200,
                     lr: float = 1e-2, standardize: bool = True, seed: int = 0) -> ProbeFit:
    torch.manual_seed(seed)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    mu = X.mean(0) if standardize else np.zeros(X.shape[1], dtype=np.float32)
    sigma = (X.std(0) + 1e-6) if standardize else np.ones(X.shape[1], dtype=np.float32)
    Z = torch.as_tensor((X - mu) / sigma)
    t = torch.as_tensor(y)
    lin = nn.Linear(Z.shape[1], 1)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=l2 / max(1, len(y)))
    lossf = nn.BCEWithLogitsLoss()
    hist = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(lin(Z).squeeze(-1), t)
        loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
    return ProbeFit(
        weight=lin.weight.detach().numpy().ravel(),
        bias=float(lin.bias.detach()),
        mu=mu.astype(np.float32),
        sigma=sigma.astype(np.float32),
        history=hist,
    )
