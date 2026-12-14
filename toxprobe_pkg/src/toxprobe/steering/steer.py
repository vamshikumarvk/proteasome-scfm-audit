"""Inference-time steering: add alpha * unit(v) to the residual stream and measure the
trade-off between the endothelial toxicity readout and the original tumor task.

The alpha sweep is reported whole. Reporting only the best alpha turns this into a
two-parameter fit that always 'works'.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from ..data.interface import CellBatch
from ..models.backbone import Backbone, Point
from ..models.extract import _pool
from ..models.hooks import HookManager


@torch.no_grad()
def steered_activations(backbone: Backbone, batch: CellBatch, layer: int,
                        direction: np.ndarray, alpha: float, read_point: Point | None = None,
                        device: str = "cpu", batch_size: int = 8,
                        pooling: str = "mean") -> tuple[np.ndarray, float]:
    """Returns (pooled activations at read_point, mean norm ratio of the intervention)."""
    backbone.eval().to(device)
    read = read_point or Point("resid", backbone.n_layers - 1)
    v = torch.as_tensor(np.asarray(direction, dtype=np.float32))
    outs, ratios = [], []
    for i in range(0, len(batch), batch_size):
        sub = batch.select(np.arange(i, min(i + batch_size, len(batch))))
        tok = backbone.tokenize(sub, device=device)
        hm = HookManager(backbone).capture(read)
        if alpha != 0.0:
            hm.steer(Point("resid", layer), v, alpha)
        with hm:
            backbone(**tok.inputs, pad_mask=tok.pad_mask)
        outs.append(_pool(hm.cache[read], tok.pad_mask.cpu(), pooling).float().numpy())
        ratios.append(getattr(hm, "last_norm_ratio", 0.0))
    return np.concatenate(outs, axis=0), float(np.mean(ratios))


def sweep(backbone: Backbone, batch: CellBatch, layer: int, direction: np.ndarray,
          alphas: Sequence[float], score_fns: dict[str, Callable[[np.ndarray], float]],
          **kw) -> list[dict]:
    """score_fns maps a metric name to a function of the read activations, e.g.
    {'endothelial_auroc': ..., 'tumor_task_auroc': ...}. Both are evaluated at every
    alpha so the cost of the intervention is never left out."""
    rows = []
    for a in alphas:
        acts, ratio = steered_activations(backbone, batch, layer, direction, a, **kw)
        row = {"alpha": a, "norm_ratio": ratio}
        row.update({name: fn(acts) for name, fn in score_fns.items()})
        rows.append(row)
    return rows


def random_direction_like(direction: np.ndarray, seed: int = 0) -> np.ndarray:
    """One matched-norm random control. Prefer `matched_norm_null` for a claim."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=direction.shape).astype(np.float32)
    return v / np.linalg.norm(v)


def matched_norm_null(direction: np.ndarray, n: int = 19, seed: int = 0) -> list[np.ndarray]:
    """A null of >=19 matched-norm random directions, not one.

    Nineteen is the smallest null that supports a one-sided claim at the 0.05 level by
    rank alone: if the real direction beats all 19, that is p <= 1/20. A single random
    direction supports nothing, and this is the null that killed comparable steering
    claims elsewhere.
    """
    return [random_direction_like(direction, seed=seed + i) for i in range(n)]


def knob_sanity_check(backbone, batch, layer: int, direction: np.ndarray,
                      alpha: float, read_point=None, **kw) -> dict:
    """Did the intervention actually move the internal state?

    Run before reporting any null. A steering result of "no effect" is uninterpretable
    if the knob was not connected: measure the change in the read activations and the
    norm ratio, and only call a null a null once both are clearly non-zero.
    """
    base, _ = steered_activations(backbone, batch, layer, direction, 0.0,
                                  read_point=read_point, **kw)
    moved, ratio = steered_activations(backbone, batch, layer, direction, alpha,
                                       read_point=read_point, **kw)
    delta = float(np.linalg.norm(moved - base) / (np.linalg.norm(base) + 1e-9))
    return {
        "relative_activation_change": delta,
        "norm_ratio": ratio,
        "knob_connected": bool(delta > 1e-4),
        "note": "if knob_connected is false, a null steering result says nothing about "
                "the direction -- fix the intervention first",
    }


def dose_response(rows: list[dict], metric: str) -> dict:
    """Monotonicity of the effect in alpha, the acceptance criterion a steering claim
    needs beyond a single working value: |rho| >= 0.5 with the whole curve reported."""
    from ..probes.metrics import spearman

    alphas = [r["alpha"] for r in rows]
    vals = [r[metric] for r in rows]
    rho = spearman(alphas, vals)
    return {"spearman_rho": rho, "passes": bool(abs(rho) >= 0.5),
            "criterion": "|rho| >= 0.5 over the alpha sweep"}


def pick_alpha(rows: list[dict], gain_key: str, cost_key: str, max_cost: float = 0.02,
               baseline_cost: float | None = None) -> dict | None:
    """Choose alpha on a VALIDATION split: the largest gain whose cost stays inside
    budget. Call this once, on validation data, then freeze alpha for the test split."""
    base = baseline_cost if baseline_cost is not None else next(
        (r[cost_key] for r in rows if r["alpha"] == 0.0), None)
    if base is None:
        raise ValueError("no alpha=0 row and no baseline_cost given")
    ok = [r for r in rows if base - r[cost_key] <= max_cost]
    return max(ok, key=lambda r: r[gain_key]) if ok else None


# ---------------------------------------------------------------------------
# The probe direction is NOT the best steering direction
# ---------------------------------------------------------------------------
# arXiv:2611.19499 (2026-11-14) finds the best probing direction is not the best
# steering direction in 59 of 60 layer x model x concept combinations, with steering
# favouring the MEAN-DIFFERENCE direction over the probe's discriminant.
#
# The reason is not mysterious. A discriminative probe is free to point along whatever
# axis best SEPARATES the classes, which includes directions that suppress nuisance
# variance; it is solving a classification problem. Steering needs the direction that
# actually MOVES the representation from one class toward the other, which is the
# difference of the class means. The two coincide only when the within-class covariance
# is isotropic, and in a residual stream it is nowhere near isotropic.
#
# Consequence for this project, and it is a trap rather than a detail: a null steering
# result obtained along the probe direction alone is a KNOWN ARTEFACT, not a finding.
# So experiment three sweeps both directions, and a null is only reportable when both
# fail.


def mean_difference_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """mean(positives) - mean(negatives), unit-normalised.

    The direction steering actually wants. Needs both classes present; raises rather
    than returning a zero or arbitrary vector, because a silently degenerate steering
    direction produces a clean-looking null.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        raise ValueError(
            f"need both classes for a mean-difference direction; got {int(pos.sum())} "
            f"positive and {int(neg.sum())} negative cells")
    v = X[pos].mean(axis=0) - X[neg].mean(axis=0)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError(
            "the class means coincide, so there is no mean-difference direction. A "
            "steering null along this direction would be meaningless.")
    return (v / n).astype(np.float32)


def candidate_directions(X: np.ndarray, y: np.ndarray,
                         probe_direction: np.ndarray) -> dict[str, np.ndarray]:
    """The directions a steering experiment must try, not just the probe's.

    Returned as a dict so every result is labelled by which direction produced it --
    reporting a steering number without saying which direction it came from is how the
    59-of-60 finding gets re-buried.
    """
    def unit(v):
        v = np.asarray(v, dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-12)

    return {
        "probe_discriminant": unit(probe_direction),
        "mean_difference": mean_difference_direction(X, y),
    }


def sweep_directions(backbone, batch, layer: int, directions: dict[str, np.ndarray],
                     alphas, score_fns: dict, **kw) -> dict:
    """Sweep alpha for EVERY candidate direction and say which steers best.

    `best_by` names the direction with the largest gain, and `probe_direction_was_best`
    records whether the probe's discriminant won. Expect it to be False: that is the
    published finding, not a bug in the run.
    """
    gain_key = next(iter(score_fns))
    out: dict[str, list[dict]] = {}
    for name, v in directions.items():
        rows = sweep(backbone, batch, layer, v, alphas, score_fns, **kw)
        for r in rows:
            r["direction"] = name
        out[name] = rows

    def best_gain(rows):
        vals = [r[gain_key] for r in rows if np.isfinite(r.get(gain_key, np.nan))]
        return max(vals) if vals else float("nan")

    gains = {k: best_gain(v) for k, v in out.items()}
    finite = {k: g for k, g in gains.items() if np.isfinite(g)}
    best = max(finite, key=finite.get) if finite else None
    cos = None
    if {"probe_discriminant", "mean_difference"} <= set(directions):
        a, b = directions["probe_discriminant"], directions["mean_difference"]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return {
        "by_direction": out,
        "best_gain_by_direction": gains,
        "best_by": best,
        "probe_direction_was_best": (best == "probe_discriminant") if best else None,
        "cosine_probe_vs_mean_difference": cos,
        "note": ("the best probing direction is not the best steering direction in 59 "
                 "of 60 combinations tested (arXiv:2611.19499), with steering "
                 "favouring the mean difference. A null along the probe direction "
                 "ALONE is a known artefact, not a finding."),
        "null_is_reportable": (
            all(not np.isfinite(g) or g <= 0 for g in gains.values())
            if gains else False),
        "null_condition": ("a steering null may only be reported when EVERY candidate "
                           "direction fails, and after knob_sanity_check passes"),
    }
