"""Transcriptional escapers: the cells a drug did not visibly do anything to.

Why this is not optional. In sci-Plex, 84.1-85.3% of drug-treated cells mount no
measurable transcriptional response ("Single-cell perturbation profiling reveals
widespread transcriptional drug escape and its dependence on baseline cell state",
NeurIPS 2026 AI4DD + AI4Science). Two consequences for this project, and the second is
the dangerous one:

  1. If most treated cells are escapers, most of our module-score positives are label
     noise, because a cell that did not respond cannot be in coupled stress.
  2. The baseline programs that predict which cells escape are LARGELY CELL-LINE
     SPECIFIC -- cross-line signature correlation <= 0.19. So "the probe fails to
     transfer across cell lines" has a ready explanation that has nothing to do with
     Geneformer's representation: the thing being predicted is itself cell-line
     specific. A transfer failure reported without the escaper fraction is
     uninterpretable.

So the escaper fraction per cell line goes in the cheap gate, and the transfer result is
reported twice: over all cells, and within responders only. If the two disagree, the
responder-only number is the one about representation.

The responder test is deliberately simple and calibrated on the data itself: a cell is a
responder when its distance from the vehicle centroid of its own cell_type x plate
stratum exceeds a quantile of the VEHICLE cells' own distances. Calibrating on vehicle
cells is what makes the threshold mean something -- it fixes the false-responder rate at
a stated level rather than at a guessed distance.
"""
from __future__ import annotations

import numpy as np

from .interface import CellBatch


def response_magnitude(batch: CellBatch, control_drugs=("DMSO",),
                       n_genes: int = 2000) -> np.ndarray:
    """Per-cell distance from the vehicle centroid of its own cell_type x plate stratum.

    Restricted to the top-`n_genes` most variable genes within the stratum, so the
    distance is not dominated by housekeeping genes that are high everywhere. Returned
    on a per-stratum scale (divided by the vehicle cells' median distance) so cells from
    different lines and plates are comparable.
    """
    n = len(batch)
    out = np.full(n, np.nan, dtype=np.float32)
    strata = np.char.add(np.char.add(batch.cell_type.astype(str), "|"),
                         batch.plate.astype(str))
    is_ctrl = np.isin(batch.drug, list(control_drugs))
    for s in np.unique(strata):
        m = np.flatnonzero(strata == s)
        ref = m[is_ctrl[m]]
        if ref.size < 5:
            # Without a vehicle arm in this stratum there is no reference to measure a
            # response against. Leaving NaN is correct: these cells cannot be called
            # responders or escapers, and a downstream count must exclude them rather
            # than silently treat them as one or the other.
            continue
        X = batch.expr[m]
        var = X.var(axis=0)
        cols = np.argsort(-var)[:min(n_genes, var.size)]
        Xc = X[:, cols]
        centroid = Xc[is_ctrl[m]].mean(axis=0)
        d = np.linalg.norm(Xc - centroid, axis=1)
        scale = np.median(d[is_ctrl[m]])
        out[m] = (d / scale if scale > 1e-9 else d).astype(np.float32)
    return out


def responder_mask(batch: CellBatch, control_drugs=("DMSO",),
                   false_responder_rate: float = 0.05,
                   n_genes: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """(responder, scored) boolean masks.

    `scored` is False where no vehicle arm was available, so the escaper fraction is
    computed over cells that could actually be judged. A cell is a responder when its
    scaled distance exceeds the (1 - false_responder_rate) quantile of the VEHICLE
    cells' own distances in the same stratum -- i.e. the threshold admits
    `false_responder_rate` of true non-responders by construction.
    """
    mag = response_magnitude(batch, control_drugs, n_genes)
    scored = np.isfinite(mag)
    resp = np.zeros(len(batch), dtype=bool)
    strata = np.char.add(np.char.add(batch.cell_type.astype(str), "|"),
                         batch.plate.astype(str))
    is_ctrl = np.isin(batch.drug, list(control_drugs))
    for s in np.unique(strata):
        m = np.flatnonzero((strata == s) & scored)
        if m.size == 0:
            continue
        ref = m[is_ctrl[m]]
        if ref.size < 5:
            continue
        thr = np.quantile(mag[ref], 1.0 - false_responder_rate)
        resp[m] = mag[m] > thr
    return resp, scored


def escaper_report(batch: CellBatch, control_drugs=("DMSO",),
                   false_responder_rate: float = 0.05,
                   twin_drugs=(), n_genes: int = 2000) -> dict:
    """Escaper fraction per cell line and per drug, plus the verdict that matters.

    The reference number to compare against is 84-85% escapers in sci-Plex. A fraction
    near that means the coupled-stress positives are mostly noise; a fraction near zero
    in a drug-treated arm is also suspicious, and usually means the vehicle arm is not
    really a vehicle arm.
    """
    resp, scored = responder_mask(batch, control_drugs, false_responder_rate, n_genes)
    is_ctrl = np.isin(batch.drug, list(control_drugs))
    treated = scored & ~is_ctrl

    def frac(mask):
        k = mask & scored
        return float(1.0 - resp[k].mean()) if k.any() else float("nan")

    per_line = {}
    for line in np.unique(batch.cell_type):
        m = (batch.cell_type == line) & treated
        per_line[str(line)] = {
            "n_treated_scored": int(m.sum()),
            "escaper_fraction": frac(m),
            "n_responders": int((m & resp).sum()),
        }
    per_drug = {}
    for d in np.unique(batch.drug[~is_ctrl]):
        m = (batch.drug == d) & treated
        per_drug[str(d)] = {
            "n_treated_scored": int(m.sum()),
            "escaper_fraction": frac(m),
            "n_responders": int((m & resp).sum()),
        }
    # Per cell line AND drug. The pooled-per-drug number hides the thing that matters:
    # escape is cell-line specific (cross-line signature correlation <= 0.19), so a
    # drug's pooled fraction can look moderate while individual lines sit near 100%.
    # These cells are what a transfer failure has to be read against.
    per_line_drug = {}
    for line in np.unique(batch.cell_type):
        for d in np.unique(batch.drug[~is_ctrl]):
            m = (batch.cell_type == line) & (batch.drug == d) & treated
            if not m.any():
                continue
            per_line_drug[f"{line}|{d}"] = {
                "cell_line": str(line), "drug": str(d),
                "n_treated_scored": int(m.sum()),
                "escaper_fraction": frac(m),
                "n_responders": int((m & resp).sum()),
            }
    overall = frac(treated)
    spread = [v["escaper_fraction"] for v in per_line.values()
              if np.isfinite(v["escaper_fraction"])]
    twin_resp = {
        str(d): per_drug.get(str(d), {}).get("n_responders")
        for dd in twin_drugs for d in np.unique(batch.drug) if str(d).lower().startswith(
            str(dd).lower()[:6])
    }
    if not np.isfinite(overall):
        verdict = ("NOT SCORED: no stratum had a usable vehicle arm, so responders "
                   "cannot be identified and the transfer result cannot be interpreted "
                   "against the escaper confound.")
    elif overall > 0.95:
        verdict = (f"ESCAPER-DOMINATED: {overall:.1%} of treated cells show no response. "
                   "Almost every module-score positive is label noise. Report this "
                   "before any AUROC.")
    elif overall > 0.6:
        verdict = (f"HIGH ESCAPE: {overall:.1%}, in line with the 84-85% sci-Plex "
                   "figure. The responder-only transfer number is the one about "
                   "representation; the all-cells number is partly about escape.")
    elif overall < 0.05:
        verdict = (f"SUSPICIOUSLY LOW: only {overall:.1%} escapers. Check that the "
                   "vehicle arm is really vehicle -- a contaminated or mislabelled "
                   "control arm makes every treated cell look like a responder.")
    else:
        verdict = f"MODERATE ESCAPE: {overall:.1%} of treated cells show no response."
    return {
        "overall_escaper_fraction": overall,
        "false_responder_rate_used": false_responder_rate,
        "n_cells_not_scorable": int((~scored).sum()),
        "per_cell_line": per_line,
        "per_cell_line_and_drug": per_line_drug,
        "per_drug": per_drug,
        "escaper_fraction_range_across_lines": (
            [float(min(spread)), float(max(spread))] if spread else None),
        "responders_in_evaluated_pair": twin_resp,
        "verdict": verdict,
        "reference": ("84.1-85.3% escapers in sci-Plex (NeurIPS 2026); the programs "
                      "predicting escape are cell-line specific, cross-line signature "
                      "correlation <= 0.19, which is an alternative explanation for "
                      "cross-cell-line transfer failure that has nothing to do with "
                      "the model's representation"),
    }
