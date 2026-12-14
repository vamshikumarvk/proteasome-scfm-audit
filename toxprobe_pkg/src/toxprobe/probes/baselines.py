"""The baselines that decide whether a probe result means anything. Same splits, same
regularization, same seeds as the real probe."""
from __future__ import annotations

import numpy as np

from ..data.interface import CellBatch
from .linear import fit_linear_probe
from .metrics import auroc


def hvg_indices(batch: CellBatch, n: int) -> np.ndarray:
    var = batch.expr.var(axis=0)
    return np.argsort(-var)[:n]


def raw_expression_baseline(train: tuple[np.ndarray, np.ndarray],
                            test: tuple[np.ndarray, np.ndarray], **kw) -> float:
    """The baseline that kills most results of this kind: if logistic regression on the
    input beats the probe at cross-cell transfer, the finding is about the label."""
    fit = fit_linear_probe(train[0], train[1], **kw)
    return auroc(test[1], fit.decision(test[0]))


def pca_baseline(train, test, n_components: int = 50, **kw) -> float:
    Xtr, ytr = train
    Xte, yte = test
    mu = Xtr.mean(0)
    _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    W = Vt[:n_components].T
    fit = fit_linear_probe((Xtr - mu) @ W, ytr, **kw)
    return auroc(yte, fit.decision((Xte - mu) @ W))


def gene_set_score_baseline(scores: dict[str, np.ndarray], y: np.ndarray,
                            keep: np.ndarray) -> float:
    """No learning at all: mean of the three axis scores as the classifier."""
    s = np.mean(np.stack([v[keep] for v in scores.values()]), axis=0)
    return auroc(y[keep], s)


def nuisance_covariate_baseline(batch: CellBatch, y: np.ndarray, train: np.ndarray,
                                test: np.ndarray, **kw) -> dict:
    """Probe on nuisance covariates ALONE: cell-cycle phase and scores, sequencing
    depth, mitochondrial fraction.

    Cell-cycle differences are significant in about two thirds of Tahoe wells and
    proteasome inhibition arrests the cycle, so phase leaks straight into any stress
    label. If these features alone approach the residual-stream probe, stop: the probe
    is reading cell state housekeeping, not a stress program.
    """
    cols, names = [], []
    for k, v in batch.covariates.items():
        v = np.asarray(v)
        if v.dtype.kind in "OUS":  # categorical, e.g. phase
            for level in np.unique(v):
                cols.append((v == level).astype(np.float32))
                names.append(f"{k}={level}")
        else:
            cols.append(v.astype(np.float32))
            names.append(k)
    if not cols:
        return {"auroc": float("nan"), "features": [],
                "note": "no covariates in this dataset; wire phase/S_score/G2M_score/"
                        "gene_count/tscp_count/pcnt_mito in the adapter"}
    X = np.stack(cols, axis=1)
    fit = fit_linear_probe(X[train], y[train], **kw)
    return {"auroc": auroc(y[test], fit.decision(X[test])), "features": names}


def perturbation_blind_baseline(batch: CellBatch, y: np.ndarray, train: np.ndarray,
                                test: np.ndarray, control_drugs=("DMSO", "untreated"),
                                **kw) -> dict:
    """A classifier that sees only vehicle cells from the same wells.

    It cannot know anything about the drug, so whatever it scores is what well identity
    alone buys. Any probe not clearly above this is reporting plate identity. PerturBench
    found covariate-only decoders score well on magnitude metrics and at random on rank
    metrics, which is exactly this failure.
    """
    ctrl = np.isin(batch.drug, list(control_drugs))
    tr = train & ctrl
    if tr.sum() < 20 or len(set(y[tr].tolist())) < 2:
        return {"auroc": float("nan"),
                "note": "not enough labelled vehicle cells to fit the blind control"}
    fit = fit_linear_probe(batch.expr[tr], y[tr], **kw)
    return {"auroc": auroc(y[test], fit.decision(batch.expr[test])), "n_train": int(tr.sum())}
