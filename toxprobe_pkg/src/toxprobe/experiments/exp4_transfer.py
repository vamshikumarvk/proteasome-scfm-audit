"""Transfer test: apply the Tahoe probe UNCHANGED to a second drug pair in a second
dataset (bortezomib vs carfilzomib in GSE217898).

This is an EXTENSION TEST, not a replication of the Sawant experiment: that paper used
HPMEC and HBMEC and produced no RNA-seq, so there is no transcriptomic ground truth to
replicate. Here we ask one question: does a coupled-stress direction learned from
bortezomib vs ixazomib in single-cell cancer-line data still separate a different
proteasome-inhibitor pair, in different endothelial cells, in bulk?

Nothing is fitted here. The probe is loaded frozen; the drug pair comes from the config,
so the same script serves any future pair.

Run: python -m toxprobe.experiments.exp4_transfer --config configs/gse217898_endothelial.yaml \
         --probe runs/tahoe/frozen_probe.npz
"""
from __future__ import annotations

import argparse
import math
import pathlib

import numpy as np

from ..config import Config
from ..models.backbone import Point
from ..models.extract import extract
from ..probes.linear import ProbeFit
from ..probes.metrics import auroc, grouped_bootstrap_auroc
from .common import setup, write_json


def load_frozen_probe(path: str) -> tuple[ProbeFit, int, str]:
    z = np.load(path, allow_pickle=False)
    fit = ProbeFit(weight=z["weight"], bias=float(z["bias"]), mu=z["mu"], sigma=z["sigma"],
                   history=[])
    return fit, int(z["layer"]), str(z["pooling"]) if "pooling" in z else "mean"


def auroc_ci_halfwidth(n_pos: int, n_neg: int, auc: float = 0.75) -> float:
    """Hanley-McNeil standard error, doubled, as a rough 95% CI half-width. The transfer test is
    small (about 20-25 bulk samples per arm), so the detectable effect has to be stated
    before the point estimate is read."""
    if n_pos < 2 or n_neg < 2:
        return float("nan")
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return 1.96 * math.sqrt(max(var, 0.0))


def main(config: str, probe: str) -> dict:
    cfg = Config.load(config)
    fit, layer, pooling = load_frozen_probe(probe)
    s = setup(cfg)

    pair = list(cfg.data.secondary_twin_drugs or cfg.data.twin_drugs)
    point = Point("resid", layer)
    acts = extract(s.backbone, s.model_input, [point], device=s.device,
                   batch_size=cfg.model.batch_size, pooling=pooling)[point]
    if acts.shape[1] != fit.weight.shape[0]:
        raise ValueError(
            f"frozen probe expects {fit.weight.shape[0]} features, got {acts.shape[1]}: "
            "the transfer test must use the same backbone and layer as the Tahoe analysis")

    b = s.batch
    vasc = np.isin(b.cell_type, cfg.data.vascular_cell_types)
    in_pair = np.isin(b.drug, pair)
    score = fit.decision(acts)

    # 1. Drug-contrast: does the frozen direction separate the two compounds at all?
    m = vasc & in_pair
    y_drug = (b.drug[m] == pair[0]).astype(int)
    contrast = grouped_bootstrap_auroc(y_drug, score[m], b.plate[m], seed=cfg.seed)

    # 2. Coupled-stress label, where this dataset can support one.
    keep = (s.labels.y >= 0) & vasc
    label = grouped_bootstrap_auroc(s.labels.y[keep], score[keep], b.plate[keep], seed=cfg.seed) \
        if keep.sum() > 10 and len(set(s.labels.y[keep])) > 1 else None

    n_a = int((b.drug[m] == pair[0]).sum())
    n_b = int(m.sum() - n_a)
    results = {
        "config": config, "frozen_probe": probe, "layer": layer, "pair": pair,
        "n_samples": {pair[0]: n_a, pair[1]: n_b},
        "drug_contrast_auroc": contrast,
        "coupled_label_auroc": label,
        "mean_score": {d: float(score[vasc & (b.drug == d)].mean()) for d in pair
                       if (vasc & (b.drug == d)).any()},
        "detectable_effect": {
            "auroc_ci_halfwidth_at_0.75": auroc_ci_halfwidth(n_a, n_b),
            "note": "if the half-width exceeds the effect you care about, a null result "
                    "here is uninformative rather than negative",
        },
        "interpretation": [
            "Higher score on bortezomib: the probe agrees with the Sawant direction but "
            "DISAGREES with the cytotoxicity measured in these very samples, where "
            "carfilzomib was more cytotoxic. Read that as coupled-stress representation "
            "being dissociated from the viability outcome, not as validation.",
            "Higher score on carfilzomib: the probe tracks the toxicity actually measured "
            "in this dataset. That is the stronger safety-monitoring result, and it "
            "contradicts the project's original premise -- report it that way.",
            "At chance: either the direction does not survive the double shift (cancer "
            "single cell -> bulk endothelium) or there is no coupled-stress signal here. "
            "With this n those two cannot be told apart; check detectable_effect first.",
            "The transfer test is an extension test. Sawant produced no RNA-seq and used HPMEC "
            "and HBMEC, so nothing here replicates that experiment.",
        ],
    }
    out = write_json(results, f"{cfg.out_dir}/exp4_transfer.json")
    print(f"wrote {out}")
    print("drug-contrast AUROC %.3f [%.3f, %.3f] (n=%d vs %d, CI half-width ~%.3f)" % (
        contrast["auroc"], contrast["ci_low"], contrast["ci_high"], n_a, n_b,
        results["detectable_effect"]["auroc_ci_halfwidth_at_0.75"]))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gse217898_endothelial.yaml")
    ap.add_argument("--probe", default="runs/tahoe/frozen_probe.npz")
    main(**vars(ap.parse_args()))
