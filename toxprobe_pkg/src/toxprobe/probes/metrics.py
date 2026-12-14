"""Metrics. Every headline number is a point estimate plus a bootstrap CI over the unit
of independence (plate or well), never over cells: cells from one well are not
independent samples and cell-level CIs are far too narrow."""
from __future__ import annotations

import numpy as np


def auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUROC, ties averaged. No sklearn dependency so it runs anywhere."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(s)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks within ties
    uniq, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def grouped_bootstrap_auroc(y: np.ndarray, score: np.ndarray, group: np.ndarray,
                            n_boot: int = 1000, seed: int = 0) -> dict:
    """Resample GROUPS (plates/wells), not cells."""
    rng = np.random.default_rng(seed)
    groups = np.unique(group)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([np.flatnonzero(group == g) for g in pick])
        v = auroc(y[idx], score[idx])
        if not np.isnan(v):
            vals.append(v)
    vals = np.asarray(vals)
    return {
        "auroc": auroc(y, score),
        "ci_low": float(np.quantile(vals, 0.025)) if vals.size else float("nan"),
        "ci_high": float(np.quantile(vals, 0.975)) if vals.size else float("nan"),
        "n_groups": int(len(groups)),
    }


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def orthogonalize(v: np.ndarray, against: np.ndarray) -> np.ndarray:
    """Remove the component of v along `against` -- used for the drug-identity control."""
    u = against / (np.linalg.norm(against) + 1e-12)
    w = v - (v @ u) * u
    return w / (np.linalg.norm(w) + 1e-12)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation, for the steering dose-response criterion (|rho| >= 0.5)."""
    ra = np.argsort(np.argsort(np.asarray(a, dtype=float)))
    rb = np.argsort(np.argsort(np.asarray(b, dtype=float)))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom else float("nan")


def performance_gap_recovered(auroc_transfer: float, auroc_floor: float,
                              auroc_ceiling: float) -> float:
    """PGR, borrowed from the eliciting-latent-knowledge literature, where this claim
    structure comes from: what fraction of the gap between a floor (a probe that saw no
    data from the held-out group, or chance) and a ceiling (a probe trained ON the
    held-out group) does the transferred probe recover?

    Reporting PGR instead of a bare transfer AUROC stops a high score from hiding the
    fact that the task was easy, and a low score from hiding that the ceiling was low
    too.
    """
    gap = auroc_ceiling - auroc_floor
    return float((auroc_transfer - auroc_floor) / gap) if abs(gap) > 1e-9 else float("nan")


class MahalanobisMonitor:
    """Deployment-time anomaly monitor on probe outputs, fit ONLY on seen groups.

    The point of a white-box safety monitor is to know when it is out of its depth. Fit
    on the cell lines the probe was trained on, then score new cells: a large distance
    says the monitor itself is off-distribution and its toxicity call should not be
    trusted. Reached ~0.95 AUROC as an anomaly detector in the LLM setting.
    """

    def __init__(self, features: np.ndarray, ridge: float = 1e-3):
        X = np.asarray(features, dtype=np.float64)
        self.mu = X.mean(0)
        cov = np.cov(X.T) + ridge * np.eye(X.shape[1])
        self.inv = np.linalg.pinv(cov)

    def distance(self, features: np.ndarray) -> np.ndarray:
        D = np.asarray(features, dtype=np.float64) - self.mu
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", D, self.inv, D), 0.0))


def within_vs_across_well(y: np.ndarray, score: np.ndarray, well: np.ndarray,
                          seed: int = 0) -> dict:
    """Report the within-well AUROC next to the across-well one, always.

    Tahoe's split-half-within-well reproducibility is 0.82-0.94 while replicate wells
    sit at ~0.5-0.6. A probe approaching the within-well ceiling is approaching a
    ceiling that does not exist across wells, and that is how a result looks strong and
    replicates at chance.
    """
    wells = np.unique(well)
    within = []
    for w in wells:
        m = well == w
        if len(set(y[m].tolist())) > 1:
            v = auroc(y[m], score[m])
            if not np.isnan(v):
                within.append(v)
    return {
        "within_well_mean": float(np.mean(within)) if within else float("nan"),
        "n_wells_scored": len(within),
        "across_well": grouped_bootstrap_auroc(y, score, well, seed=seed),
        "inflation_warning": "same-well evaluation inflates AUROC by roughly 0.2-0.4; "
                             "the across-well number is the real one",
    }
