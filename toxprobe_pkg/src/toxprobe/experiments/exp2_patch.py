"""H2: is the bortezomib-vs-carfilzomib divergence carried by a localizable set of
native components?

Readout = the coupled-stress direction learned in exp1, applied to the final layer, so
the patching metric is the same quantity H1 is about.

Run: python -m toxprobe.experiments.exp2_patch --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

from ..config import Config
from ..models.backbone import Point
from ..patching.joint import (joint_scan, patch_everything_ceiling, reporting_checklist,
                              run_joint_patch, transport_contrast)
from ..patching.patch import (make_pairs, npe_bootstrap, random_component_control,
                              run_patch, scan_heads, scan_layers)
from .common import setup, write_json


def main(config: str, direction_path: str | None = None) -> dict:
    cfg = Config.load(config)
    s = setup(cfg)
    dpath = pathlib.Path(direction_path or f"{cfg.out_dir}/stress_direction.npy")
    if not dpath.exists():
        raise FileNotFoundError(f"{dpath} not found -- run exp1_probe first")
    v = np.load(dpath)

    def readout(pooled: np.ndarray) -> np.ndarray:
        return pooled @ v

    vascular = s.batch.where(cell_types=cfg.data.vascular_cell_types)
    pairs = make_pairs(vascular, cfg.data.twin_drugs[0], cfg.data.twin_drugs[1],
                       match_on=[k for k in cfg.data.match_on if k != "cell_type"],
                       max_pairs=64, seed=cfg.seed)
    kw = dict(align=cfg.patching.align, device=s.device,
              batch_size=cfg.model.batch_size, pooling=cfg.probe.pooling)

    # Empirical ceiling: patch the FINAL residual stream with the same alignment. Under
    # gene-matched alignment only the shared gene positions can be written, so NPE is
    # bounded well below 1 and a raw NPE of 0.2 may be a complete effect. Every NPE is
    # therefore also reported relative to this ceiling.
    # The denominator every NPE in this experiment is divided by. NOT a final-layer
    # patch: that is one site and leaves unmatched positions carrying target values, so
    # it is smaller than a mid-network patch and inflates every ratio. See
    # patch_everything_ceiling for the full reasoning.
    ceiling = patch_everything_ceiling(s.backbone, pairs, readout, **kw)
    ceiling.pop("per_cell")

    layer_scan = scan_layers(s.backbone, pairs, readout, kinds=cfg.patching.components, **kw)
    for r in layer_scan:
        r["npe_ci"] = npe_bootstrap(r, seed=cfg.seed)
        r["npe_relative_to_ceiling"] = r["npe"] / ceiling["npe"] if ceiling["npe"] else float("nan")
        r.pop("per_cell")

    top_layers = [r["point"] for r in sorted(
        (x for x in layer_scan if x["point"].startswith("attn_preout")),
        key=lambda x: -abs(x["npe"] if x["npe"] == x["npe"] else 0))[:3]]
    head_scan = scan_heads(s.backbone, pairs, readout,
                           layers=[int(p.split("@")[1]) for p in top_layers], **kw)
    for r in head_scan:
        r["npe_ci"] = npe_bootstrap(r, seed=cfg.seed)
        r["npe_relative_to_ceiling"] = r["npe"] / ceiling["npe"] if ceiling["npe"] else float("nan")
        r.pop("per_cell")

    n_comp = max(1, int(cfg.patching.top_k_frac * s.backbone.n_layers * s.backbone.n_heads))
    controls = random_component_control(s.backbone, pairs, readout, n_components=n_comp,
                                        n_draws=3, seed=cfg.seed, **kw)
    for r in controls:
        r["npe_relative_to_ceiling"] = r["npe"] / ceiling["npe"] if ceiling["npe"] else float("nan")
        r.pop("per_cell")

    # --- JOINT patching, now the primary measurement -------------------------
    # Single-site patching cannot establish an interaction between components: the miss
    # is ~30% of the hypothesis class at two sites and ~71% at five, and joint two-site
    # patching beat single-site in 171 of 185 runs (arXiv:2611.39166). The coupled-
    # stress hypothesis is precisely an interaction claim -- if the proteotoxic, ISR and
    # oxidative arms route through separate components, every single-site patch looks
    # weak and the mechanism reads as diffuse. So the headline is the joint scan.
    candidates = [Point(k, l) for k in cfg.patching.components
                  for l in range(s.backbone.n_layers)]
    joint = joint_scan(s.backbone, pairs, candidates, readout,
                       top_k=cfg.patching.joint_top_k, **kw)

    # Ceiling-relative NPE on the JOINT results too. The single-site scans had this from
    # the start, and the joint scan -- now the headline -- was missing it: a reader would
    # have been comparing the headline number against zero instead of against what is
    # attainable. On a rank-value-encoded model a patch moves gene IDENTITY, not
    # magnitude, so only the genes tokenised in both runs can be written and raw NPE is
    # capped by matched_fraction well below 1. A joint NPE of 0.2 against a ceiling of
    # 0.3 is a two-thirds effect, not a weak one.
    def _rel(x):
        return x / ceiling["npe"] if ceiling["npe"] else float("nan")

    for r in joint["singles"] + joint["joints"]:
        r["npe_relative_to_ceiling"] = _rel(r["npe"])
    joint["best_single_npe_relative_to_ceiling"] = _rel(joint["best_single_npe"])
    joint["best_joint_npe_relative_to_ceiling"] = _rel(joint["best_joint_npe"])
    joint["ceiling_npe"] = ceiling["npe"]
    joint["ceiling_note"] = (
        "the patch-everything ceiling, measured by patching the final residual stream "
        "under the SAME alignment. Read every NPE against it: rank-value encoding means "
        "a patch transports gene identity rather than magnitude, so only the shared "
        "vocabulary is writable and raw NPE cannot reach 1.")

    # The four-point contrast on the best pair found: target, A, B, A+B.
    contrast = None
    if joint.get("no_joint_pairs_possible"):
        print("NO JOINT CLAIM POSSIBLE:", joint["no_joint_pairs_reason"])
    if joint["joints"]:
        def _pt(sp):
            kind, layer = sp.split("@")
            return Point(kind, int(layer))
        best_pair = max(joint["joints"], key=lambda j: (j["npe"] if np.isfinite(j["npe"])
                                                        else -np.inf))
        a, b = (_pt(x) for x in best_pair["points"])
        contrast = transport_contrast(s.backbone, pairs, a, b, readout,
                                      n_boot=cfg.patching.n_boot, seed=cfg.seed, **kw)
        contrast["ceiling_npe"] = ceiling["npe"]
        for k in ("npe_a", "npe_b", "npe_joint"):
            contrast[f"{k}_relative_to_ceiling"] = _rel(contrast[k])
        contrast["interaction_relative_to_ceiling"] = _rel(contrast["interaction"])

    clean_gap = layer_scan[0]["clean_gap"] if layer_scan else float("nan")
    results = {
        "config": config,
        "n_pairs": pairs.source.expr.shape[0],
        "matched_on": pairs.keys,
        "align": cfg.patching.align,
        "clean_gap": clean_gap,
        "ceiling": ceiling,
        "matched_fraction": ceiling.get("matched_fraction"),
        "joint_scan": joint,
        "transport_contrast": contrast,
        "layer_scan": layer_scan,
        "head_scan": head_scan,
        "random_component_control": controls,
        "summary": {
            "max_npe_layer": max((r["npe"] for r in layer_scan if r["npe"] == r["npe"]), default=float("nan")),
            "max_npe_head": max((r["npe"] for r in head_scan if r["npe"] == r["npe"]), default=float("nan")),
            "max_npe_random_control": max((r["npe"] for r in controls if r["npe"] == r["npe"]), default=float("nan")),
            "n_components_in_control": n_comp,
            "best_single_npe": joint["best_single_npe"],
            "best_joint_npe": joint["best_joint_npe"],
            "joint_gain_over_single": joint["joint_gain"],
        },
        "notes": [
            "The HEADLINE is the joint patch, not the single-site scan. Single-site "
            "patching cannot establish an interaction between components -- the miss is "
            "~30% of the hypothesis class at two sites and ~71% at five, and joint "
            "two-site patching beat single-site in 171 of 185 runs "
            "(arXiv:2611.39166). A per-site scan that finds nothing is NOT evidence "
            "that the mechanism is diffuse.",
            "transport_contrast gives the four measurements that separate an additive "
            "effect from a genuine interaction: clean target, A alone, B alone, A and B "
            "together, with a bootstrap CI over pairs.",
            "NPE is undefined when clean_gap is near zero; check clean_gap first.",
            "align='gene_matched' is required for rank-value-encoded models (Geneformer).",
            "H2 is refuted if random size-matched components reach comparable NPE.",
            "Compare npe_relative_to_ceiling, not raw npe: gene-matched alignment can only "
            "write the shared gene positions (matched_fraction), which caps raw NPE.",
        ],
    }
    results["reporting_checklist"] = reporting_checklist({
        **(contrast or {}), "clean_gap": clean_gap,
        "matched_fraction": ceiling.get("matched_fraction"),
        "n_sites": 2 if contrast else 1,
        "random_control_npe": results["summary"]["max_npe_random_control"],
        "npe_relative_to_ceiling": ceiling.get("npe"),
    })
    out = write_json(results, f"{cfg.out_dir}/exp2_patch.json")
    print(f"wrote {out}")
    if contrast:
        print("JOINT: %s" % contrast["verdict"])
        print("  npe A %.3f | B %.3f | joint %.3f | interaction %.3f CI %s" % (
            contrast["npe_a"], contrast["npe_b"], contrast["npe_joint"],
            contrast["interaction"], [round(x, 3) for x in contrast["interaction_ci"]]))
        print("  vs ceiling %.3f: joint reaches %.0f%% of what is attainable "
              "(matched_fraction %.2f)" % (
                  ceiling["npe"], 100 * contrast["npe_joint_relative_to_ceiling"],
                  contrast["matched_fraction"]))
    if not results["reporting_checklist"]["all_met"]:
        print("  checklist NOT met:", results["reporting_checklist"]["missing"])
    print("clean gap %.4f | best layer NPE %.3f | best head NPE %.3f | random control %.3f" % (
        clean_gap, results["summary"]["max_npe_layer"], results["summary"]["max_npe_head"],
        results["summary"]["max_npe_random_control"]))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--direction-path", default=None)
    main(**vars(ap.parse_args()))
