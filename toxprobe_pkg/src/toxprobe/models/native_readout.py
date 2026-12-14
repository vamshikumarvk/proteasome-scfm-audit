"""The model's OWN output, as opposed to a readout we fitted.

Why this module exists
----------------------
Experiment one's headline was a gap between a probe on an intermediate layer and a
"model output" readout on the final layer. Both were linear heads WE fit. A reviewer's
sharpest objection, and it is correct, is that such a gap is a gap between two of our own
constructs: we chose both readouts' capacity, training data and layer, so the comparison
cannot by itself say anything about the model.

Worse, there is a boring explanation that needs no toxicity at all. In pretrained
transformers the final layers specialise toward the pretraining objective, so an
intermediate layer routinely carries more linearly decodable information about almost any
label. A probe-beats-final-layer gap is close to a generic property of the architecture.

This module replaces the fitted "output" with one the model shipped with. Geneformer's
pretraining objective is masked gene prediction, so the rank its own head assigns a gene
is the model's own statement about the cell. The claim becomes:

    the intermediate state separates coupled stress, while the model's own
    masked-gene head does not rank the stress genes up in stressed cells

which is a dissociation between the model and itself. No readout of ours sits on the
output side of it.

What is still ours, stated plainly
----------------------------------
The LABEL is ours (module-score positives), the gene set is ours, and masked gene
prediction is not a toxicity question, so the head is being asked something adjacent to
what it was trained on rather than the thing a user would ask. The fitted linear readout
is kept as a secondary comparison and must be labelled a construct wherever it appears.
What this module buys is that the PRIMARY output side is not of our making.
"""
from __future__ import annotations

import numpy as np
import torch

from ..data.interface import CellBatch


def native_stress_score(backbone, batch: CellBatch, stress_token_ids: list[int],
                        control_token_ids: list[int], device: str = "cpu",
                        batch_size: int = 4) -> dict:
    """Per cell: how high the checkpoint's own masked-gene head ranks the stress genes,
    minus how high it ranks a control gene set, at the same masked positions.

    The control subtraction is not decoration. A head asked to fill a masked
    high-expression slot will favour genes that are globally abundant, and the stress
    genes are abundant, so an uncorrected score mostly measures the corpus prior rather
    than this cell. Subtracting a control set read at the SAME positions removes the part
    of the score that any cell would have produced.
    """
    if not stress_token_ids:
        raise ValueError("no stress gene survived tokenization; the native readout has "
                         "nothing to score (check symbols-vs-Ensembl and vocab coverage)")
    if not control_token_ids:
        raise ValueError("no control genes; an uncorrected native score mostly measures "
                         "the corpus abundance prior, so this is not allowed to default")
    if set(stress_token_ids) & set(control_token_ids):
        raise ValueError(
            "the stress and control gene sets overlap, so the control subtraction would "
            "remove part of the signal it exists to isolate")
    # Fails here rather than inside the loop if the checkpoint has no usable head, so
    # the run does not spend an hour before reporting the readout is unavailable.
    backbone.masked_gene_head()

    stress_t = torch.tensor(sorted(set(stress_token_ids)), device=device)
    ctrl_t = torch.tensor(sorted(set(control_token_ids)), device=device)
    scores, n_masked_per_cell = [], []

    for i in range(0, len(batch), batch_size):
        sl = np.arange(i, min(i + batch_size, len(batch)))
        tok = backbone.tokenize(batch.select(sl), device=device)
        ids = next(iter(tok.inputs.values()))
        # Mask exactly the positions where a stress gene sits in THIS cell. Masking
        # fixed positions instead would ask about a different gene in each cell.
        is_stress = torch.isin(ids, stress_t) & tok.pad_mask
        logprobs = backbone.mask_and_predict(tok, is_stress)

        for r in range(ids.shape[0]):
            pos = torch.nonzero(is_stress[r], as_tuple=True)[0]
            n_masked_per_cell.append(int(pos.numel()))
            if pos.numel() == 0:
                # No stress gene in this cell's context window. NaN, never 0: a zero
                # would read as "the head ranked them at the control level", which is a
                # measurement, whereas this is the absence of one.
                scores.append(float("nan"))
                continue
            lp = logprobs[r, pos]                      # masked positions x vocab
            scores.append(float((lp[:, stress_t].mean() - lp[:, ctrl_t].mean()).item()))

    s = np.asarray(scores, dtype=float)
    return {
        "score": s,
        "n_scored": int(np.isfinite(s).sum()),
        "n_unscored": int((~np.isfinite(s)).sum()),
        "mean_masked_positions_per_cell": float(np.mean(n_masked_per_cell)),
        "definition": (
            "mean log P(stress genes) - mean log P(control genes), from the "
            "checkpoint's own masked-gene head, at the positions where that cell's "
            "stress genes sit, with those positions masked"),
        "is_fitted_by_us": False,
    }


def native_vs_internal_gap(native_score: np.ndarray, probe_decision: np.ndarray,
                           label: np.ndarray, auroc_fn,
                           inversion_threshold: float = 0.6) -> dict:
    """The headline comparison, with the output side not fitted by us.

    Both sides are scored by AUROC against the same label on the same cells, so the only
    difference is where the number came from: an intermediate state we probed, versus the
    model's own head. Reported with the native side's orientation checked, because a head
    that ranks stress genes DOWN in stressed cells is still carrying the information --
    it would score near 0, not 0.5, and calling that "the output does not know" would be
    plainly wrong.
    """
    keep = np.isfinite(native_score) & np.isfinite(probe_decision) & (label >= 0)
    if keep.sum() < 20 or len(set(label[keep].tolist())) < 2:
        return {"gap": float("nan"),
                "note": f"only {int(keep.sum())} scorable cells, or one class present"}
    a_native_raw = auroc_fn(label[keep], native_score[keep])
    a_native = max(a_native_raw, 1 - a_native_raw)
    a_probe_raw = auroc_fn(label[keep], probe_decision[keep])
    a_probe = max(a_probe_raw, 1 - a_probe_raw)
    # Three outcomes, not two. A head that carries NOTHING lands below 0.5 half the
    # time by chance, so "raw < 0.5" cannot by itself mean the sign is reversed -- that
    # would label a null head as "the information is present, merely inverted", which is
    # both false and flattering in the wrong direction.
    #
    # A fixed cutoff does not fix it either: at n=160 a null AUROC clears 0.6 a few
    # percent of the time, which over a handful of labels is a near-certain false
    # inversion. The test has to scale with the sample size, so it is a confidence
    # interval on the AUROC (Hanley-McNeil standard error) that must exclude chance.
    n_pos = int((label[keep] == 1).sum())
    n_neg = int((label[keep] == 0).sum())
    q1 = a_native / (2 - a_native)
    q2 = 2 * a_native ** 2 / (1 + a_native)
    se = float(np.sqrt(max(
        (a_native * (1 - a_native) + (n_pos - 1) * (q1 - a_native ** 2)
         + (n_neg - 1) * (q2 - a_native ** 2)) / (n_pos * n_neg), 0.0)))
    ci_lo, ci_hi = a_native - 1.96 * se, a_native + 1.96 * se
    beats_chance = ci_lo > 0.5
    inverted = bool(a_native_raw < 0.5 and beats_chance
                    and a_native >= inversion_threshold)
    uninformative = not beats_chance or a_native < inversion_threshold
    return {
        "native_output_auroc": a_native,
        "native_output_auroc_raw": a_native_raw,
        "native_output_was_inverted": inverted,
        "native_output_uninformative": bool(uninformative),
        "inversion_threshold": inversion_threshold,
        "native_output_auroc_ci": [ci_lo, ci_hi],
        "native_output_beats_chance": bool(beats_chance),
        "native_output_se": se,
        "internal_probe_auroc": a_probe,
        "gap": a_probe - a_native,
        "gap_uses_oriented_native_auroc": True,
        "n_cells": int(keep.sum()),
        "output_side_fitted_by_us": False,
        "interpretation": (
            "the model's own head ranks the stress genes DOWN in stressed cells, which "
            "means the information IS present in the output -- with the sign reversed. "
            "This is NOT a silent failure and must not be reported as one."
            if inverted else
            "the model's own head carries no usable signal about this label in either "
            "direction, so there is no output-side number to compare against. Report "
            "this as the native readout failing on this label, NOT as a "
            "probe-versus-output gap: a gap against a broken instrument is not evidence."
            if uninformative else
            "the internal state separates coupled stress better than the model's own "
            "pretraining head reports it. The output side was not fitted by us, so this "
            "gap is between the model and itself."),
    }
