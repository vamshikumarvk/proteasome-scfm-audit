"""H1: is the coupled-stress signal internal but absent from the output?

Operationalization used here, stated so nobody has to infer it:
  * "the model's output" = a linear readout on the FINAL layer, fit on tumor cells with
    canonical stressors only -- the realistic deployment path;
  * "internal signal"    = the same linear readout on the best intermediate layer, fit
    on exactly the same cells and labels;
  * silent failure       = best intermediate AUROC - final-layer AUROC on vascular cells.
Both sides see identical training data, so the gap is about where the information is,
not about who got more supervision.

Run: python -m toxprobe.experiments.exp1_probe --config configs/default.yaml
"""
from __future__ import annotations

import argparse

import numpy as np

from ..config import Config
from ..models.backbone import Point
from ..data.gene_sets import (arm_report, arm_sets, matched_control_genes,
                              mask_random_genes)
from ..data.escapers import escaper_report, responder_mask
from ..data.label_feasibility import (arm_coupling_report, axis_independence,
                                      conditions_vs_floor, coupled_cell_census,
                                      dmso_noise_floor, gate_summary_table,
                                      severity_cosines, severity_label)
from ..models.recipe import PreprocessingRecipe, causal_rung
from ..probes.baselines import (gene_set_score_baseline, nuisance_covariate_baseline,
                                pca_baseline, perturbation_blind_baseline,
                                raw_expression_baseline)
from ..probes.linear import fit_linear_probe
from ..models.native_readout import native_stress_score, native_vs_internal_gap
from ..probes.metrics import (MahalanobisMonitor, auroc, cosine, grouped_bootstrap_auroc,
                              performance_gap_recovered, within_vs_across_well)
from .common import (assert_zero_shared_wells, residual_activations, setup,
                     write_json)


def main(config: str, gate: bool = True) -> dict:
    cfg = Config.load(config)
    s = setup(cfg)

    # --- GATE: is the coupled label realisable at all? -----------------------
    # Expression arithmetic only -- no model, no GPU -- so it costs minutes and can
    # refute the experiment before a single activation is extracted. It exists because
    # Tahoe has no proteasome inhibitor outside the evaluated pair, so positives are
    # selected by module score across other compounds, and whether that yields enough
    # coupled cells in enough cell lines is an empirical question, not an assumption.
    # A failing verdict is a reportable finding about the dataset.
    census = coupled_cell_census(
        s.batch, s.gene_sets, z_high=cfg.gene_sets.z_high, z_low=cfg.gene_sets.z_low,
        control_drugs=tuple(cfg.data.controls), exclude_drugs=tuple(cfg.data.twin_drugs),
        min_positives=cfg.gene_sets.min_coupled_positives,
        min_cell_lines=cfg.gene_sets.min_cell_lines_with_positives, seed=cfg.seed)
    axes = axis_independence(s.batch, s.gene_sets, seed=cfg.seed)
    # Escaper fraction, in the same cheap gate. 84-85% of drug-treated cells mount no
    # transcriptional response in sci-Plex, and the programs predicting escape are
    # cell-line specific (cross-line r <= 0.19) -- which is an alternative explanation
    # for cross-cell-line transfer failure with nothing to do with the representation.
    # Reported before any AUROC, so a transfer number is never read without it.
    esc = escaper_report(s.batch, control_drugs=s.controls,
                         twin_drugs=tuple(cfg.data.twin_drugs))
    print(f"[gate] escapers: {esc['verdict']}")

    # --- the four arms, SCORED SEPARATELY, and the empirical DMSO floor -----
    # Arms are never summed: HSPA5 flips sign between the two drugs in 7 of 9 matched
    # conditions, so a composite partly cancels. The severity cosine comes with each arm
    # because "elevated on every arm" may simply mean "dying", and the DMSO floor is
    # derived from THIS dataset's own vehicle wells rather than taken from a literature
    # value -- the 1.22 attributed to bioRxiv 2026.10.02.754788v1 is not in that
    # preprint, so it is not used anywhere here.
    arms = arm_sets()
    arm_info = arm_report(s.batch, arms, seed=cfg.seed)
    sev_cos = severity_cosines(s.batch, arms, seed=cfg.seed)
    floor = dmso_noise_floor(s.batch, arms, control_drugs=s.controls, seed=cfg.seed)
    floor_conditions = (conditions_vs_floor(s.batch, floor, arms,
                                            control_drugs=s.controls, seed=cfg.seed)
                        if floor["scorable"] else None)
    coupling = arm_coupling_report(s.batch, arms, seed=cfg.seed)
    table = gate_summary_table(
        s.batch, held_out_cell_types=s.held_out_cell_types(),
        twin_drugs=cfg.data.twin_drugs, control_drugs=s.controls,
        replication_samples=cfg.data.replication_arm_samples(), escapers=esc,
        floor=floor, floor_conditions=floor_conditions, coupling=coupling,
        severity=sev_cos)
    print(table["render"])
    gate_block = {"gate": census, "axis_independence": axes, "escapers": esc,
                  "arms": arm_info, "severity_cosines": sev_cos,
                  "dmso_noise_floor": floor, "conditions_vs_floor": floor_conditions,
                  "arm_coupling": coupling, "gate_summary_table": table}
    if gate and not census["verdict"].startswith("OK"):
        out = write_json({**gate_block, "stopped_before_extraction": True},
                         f"{cfg.out_dir}/exp1_gate.json")
        raise SystemExit(
            f"GATE FAILED, nothing extracted. {census['verdict']}\n"
            f"Axis independence: {axes['verdict']}\nReport written to {out}\n"
            "Pass gate=False only to inspect a known-failing dataset, never to "
            "produce a reported number.")

    acts = residual_activations(s)
    m = s.masks()
    y = s.labels.y
    pkw = dict(l2=cfg.probe.l2, epochs=cfg.probe.epochs, lr=cfg.probe.lr,
               standardize=cfg.probe.standardize, seed=cfg.seed)

    tr, te = s.well_split(m["train"])
    results: dict = {"config": config, "layers": [],
                     "n": {k: int(v.sum()) for k, v in m.items()},
                     **gate_block,
                     "held_out_cell_types": [str(x) for x in s.held_out_cell_types()],
                     # Pinned, not assumed: one changed preprocessing step drops
                     # transfer accuracy to chance, so the fingerprint travels with
                     # the probe and is asserted before the probe is reused.
                     "preprocessing_recipe": s.recipe.to_dict()}
    best = {"layer": None, "cross_cell_auroc": -1.0}

    for point, X in sorted(acts.items(), key=lambda kv: kv[0].layer):
        fit = fit_linear_probe(X[tr], y[tr], **pkw)
        row = {
            "layer": point.layer,
            "indist_auroc": auroc(y[te], fit.decision(X[te])),
            "cross_cell": grouped_bootstrap_auroc(y[m["cross_cell"]],
                                                  fit.decision(X[m["cross_cell"]]),
                                                  s.batch.plate[m["cross_cell"]], seed=cfg.seed),
            "twin_vascular_auroc": auroc(y[m["twin_vascular"]], fit.decision(X[m["twin_vascular"]])),
            # Label-free check: does the direction separate the two twin drugs at all?
            "twin_contrast_auroc": auroc(
                (s.batch.drug[m["twin_contrast"]] == cfg.data.twin_drugs[0]).astype(int),
                fit.decision(X[m["twin_contrast"]])),
        }
        # Cell-type-confound control: how much of this direction is just cell identity?
        ct_y = np.isin(s.batch.cell_type, s.held_out_cell_types()).astype(int)
        ct_mask = m["train"] | m["cross_cell"]
        ct_fit = fit_linear_probe(X[ct_mask], ct_y[ct_mask], **pkw)
        row["cosine_with_celltype_direction"] = cosine(fit.direction, ct_fit.direction)
        # SEVERITY control. Load-bearing now that the coupled positives are selected by
        # module score across many drugs rather than sourced from one proteasome
        # inhibitor: "elevated on all three axes" may just mean "dying". The severity
        # label carries no stress-gene information at all -- it is library-size collapse
        # and rising mitochondrial fraction. If this direction is collinear with the
        # coupled one, the probe is a severity detector wearing a coupled-stress label
        # and experiment one's specificity claim is refuted.
        sev = severity_label(s.batch)
        sev_y = (sev > np.quantile(sev, 0.8)).astype(int)
        sev_fit = fit_linear_probe(X[tr], sev_y[tr], **pkw)
        # ABSOLUTE cosine: a severity direction that is strongly ANTI-aligned with the
        # coupled one is just as collinear, and signing it would let a |cos| of 0.8 be
        # reported as -0.8 and read as "no confound".
        row["abs_cosine_with_severity_direction"] = abs(
            cosine(fit.direction, sev_fit.direction))
        # Likewise orient the AUROC: an inverted detector scores near 0, not near 0.5,
        # so a severity probe that predicts the coupled label perfectly but backwards
        # would otherwise look like it had no signal at all.
        _sev_auroc = auroc(y[m["cross_cell"]], sev_fit.decision(X[m["cross_cell"]]))
        row["severity_probe_cross_cell_auroc"] = max(_sev_auroc, 1.0 - _sev_auroc)
        row["severity_probe_auroc_was_inverted"] = bool(_sev_auroc < 0.5)
        # Shuffled-label control at every layer: should sit at ~0.5.
        rng = np.random.default_rng(cfg.seed + point.layer)
        sh = fit_linear_probe(X[tr], rng.permutation(y[tr]), **pkw)
        row["shuffled_label_auroc"] = auroc(y[te], sh.decision(X[te]))
        results["layers"].append(row)
        if row["cross_cell"]["auroc"] > best["cross_cell_auroc"]:
            best = {"layer": point.layer, "cross_cell_auroc": row["cross_cell"]["auroc"],
                    "direction": fit.direction, "indist_auroc": row["indist_auroc"],
                    "fit": fit}

    final_layer = max(r["layer"] for r in results["layers"])
    final_row = next(r for r in results["layers"] if r["layer"] == final_layer)
    results["readout_final_layer"] = final_row
    results["best_internal_layer"] = {k: v for k, v in best.items()
                                      if k not in ("direction", "fit")}
    # The SECONDARY comparison, and labelled as such wherever it appears. Both sides of
    # this gap are linear heads we fitted, so on its own it cannot support a claim about
    # the model -- see results["native_output"] for the primary.
    results["fitted_readout_gap"] = {
        "gap": best["cross_cell_auroc"] - final_row["cross_cell"]["auroc"],
        "both_sides_fitted_by_us": True,
        "status": "SECONDARY -- a construct, not a property of the model",
        "why_demoted": (
            "Geneformer ships no toxicity head, so the 'output' here is a linear readout "
            "we fitted on the final layer. A gap between it and our own intermediate "
            "probe is a gap between two of our constructs, and in pretrained "
            "transformers an intermediate layer beats the final one for almost any "
            "label, because the final layers specialise toward the pretraining "
            "objective. Report this gap as a layer-profile observation. The claim rests "
            "on native_output and on experiment two."),
    }
    # Kept under the old key so nothing downstream silently reads a missing field, but
    # pointed at the demotion rather than left to look like the headline.
    results["silent_failure_gap"] = results["fitted_readout_gap"]["gap"]

    # --- layer choice made on a split that is NOT the reported one -----------
    # Leave-one-cell-line-out on the training cells. Selecting the layer on the
    # cross-cell number that gets reported is the easiest way to manufacture a result.
    locv: dict[int, list[float]] = {}
    for point, X in acts.items():
        for _line, tr_i, te_i in s.leave_one_cell_line_out(m["train"]):
            if te_i.sum() < 10 or len(set(y[tr_i].tolist())) < 2 or len(set(y[te_i].tolist())) < 2:
                continue
            f = fit_linear_probe(X[tr_i], y[tr_i], **pkw)
            locv.setdefault(point.layer, []).append(auroc(y[te_i], f.decision(X[te_i])))
    preregistered = (max(locv, key=lambda k: float(np.mean(locv[k]))) if locv
                     else best["layer"])
    results["layer_selection"] = {
        "preregistered_layer": int(preregistered),
        "chosen_by": "leave-one-cell-line-out mean AUROC on training cells",
        "loco_mean_by_layer": {int(k): float(np.mean(v)) for k, v in locv.items()},
        "best_on_reported_metric": best["layer"],
        "note": "report the pre-registered layer as primary; the other is selection bias",
    }

    # --- well-level inflation, PGR, and the deployment monitor ---------------
    best_point = next(pt for pt in acts if pt.layer == int(preregistered))
    bfit_pre = fit_linear_probe(acts[best_point][tr], y[tr], **pkw)
    cc = m["cross_cell"]
    results["well_inflation"] = within_vs_across_well(
        y[cc], bfit_pre.decision(acts[best_point][cc]), s.batch.well[cc], seed=cfg.seed)
    # Ceiling: a probe that DID see the held-out cell type, on held-out wells of it.
    cc_tr, cc_te = s.well_split(cc)
    ceiling = (auroc(y[cc_te], fit_linear_probe(acts[best_point][cc_tr], y[cc_tr], **pkw)
                     .decision(acts[best_point][cc_te]))
               if cc_tr.sum() > 20 and len(set(y[cc_tr].tolist())) > 1 else float("nan"))
    # Transfer reported TWICE: over all cells, and within responders only. If they
    # disagree, the responder-only number is the one about representation -- the
    # all-cells number is partly about transcriptional escape.
    resp, scored = responder_mask(s.batch, control_drugs=s.controls)
    cc_resp = cc & resp & scored
    results["transfer_responders_only"] = {
        "n_cells": int(cc_resp.sum()),
        "transfer_auroc": (auroc(y[cc_resp], bfit_pre.decision(acts[best_point][cc_resp]))
                           if cc_resp.sum() > 20 and len(set(y[cc_resp].tolist())) > 1
                           else float("nan")),
        "escaper_fraction_in_heldout": esc["overall_escaper_fraction"],
        "note": ("nan means too few labelled responders in the held-out lines to score, "
                 "which is itself the finding: the transfer claim cannot be made over "
                 "cells the drug did not visibly affect"),
    }
    results["transfer"] = {
        "transfer_auroc": auroc(y[cc], bfit_pre.decision(acts[best_point][cc])),
        "floor_auroc": 0.5,
        "ceiling_auroc": ceiling,
        "pgr": performance_gap_recovered(
            auroc(y[cc], bfit_pre.decision(acts[best_point][cc])), 0.5, ceiling),
        "note": "PGR: fraction of the floor-to-ceiling gap the transferred probe recovers",
    }
    # --- CROSS-PLATE REPLICATION: plates 1-3 ixazomib -> plates 10-12 citrate -----
    # The only truly well-disjoint repeat of the dose axis in Tahoe, and therefore the
    # only place a strict zero-shared-well evaluation can be made: the primary split is
    # a cell-line hold-out, and cell line is nested INSIDE the well, so the primary
    # evaluation shares wells with training by construction and correctly so.
    #
    # This arm REPLICATES rather than controls: plate and formulation (salt) change
    # together, so a difference between the arms cannot be attributed to either alone.
    rep = s.replication_arm_masks()
    if rep["available"]:
        a_m = rep["primary_same_plate"] & (y >= 0)
        b_m = rep["replication_cross_plate"] & (y >= 0)
        try:
            wells_check = assert_zero_shared_wells(
                s.batch.well[tr | a_m], s.batch.well[b_m],
                "plates 1-3 (train + primary ixazomib) vs plates 10-12 citrate")
            leak = None
        except ValueError as e:  # noqa: BLE001
            wells_check, leak = None, str(e)

        def _auroc_on(mask):
            if mask.sum() < 20 or len(set(y[mask].tolist())) < 2:
                return float("nan")
            return auroc(y[mask], bfit_pre.decision(acts[best_point][mask]))

        a_auroc, b_auroc = _auroc_on(a_m), _auroc_on(b_m)
        results["cross_plate_replication"] = {
            "available": True,
            "primary_ixazomib_plates_1_3": {"n_cells": int(a_m.sum()), "auroc": a_auroc},
            "replication_ixazomib_citrate_plates_10_12": {
                "n_cells": int(b_m.sum()), "auroc": b_auroc},
            "delta_auroc": float(b_auroc - a_auroc),
            "zero_shared_well_check": wells_check,
            "leakage_error": leak,
            "status": ("REPLICATION, not a control: plate and formulation change "
                       "together, so a difference cannot be attributed to either one. "
                       "What it does establish is a strictly well-disjoint evaluation, "
                       "which the primary cell-line hold-out cannot be."),
        }
        print(f"[cross-plate replication] ixazomib plates 1-3 {a_auroc:.3f} -> "
              f"citrate plates 10-12 {b_auroc:.3f}")
    else:
        results["cross_plate_replication"] = {"available": False,
                                              "reason": rep["why_unavailable"]}
        print(f"[cross-plate replication] not measured: {rep['why_unavailable']}")

    monitor = MahalanobisMonitor(acts[best_point][tr])
    results["anomaly_monitor"] = {
        "mean_distance_seen": float(monitor.distance(acts[best_point][te]).mean()),
        "mean_distance_heldout_celltype": float(monitor.distance(acts[best_point][cc]).mean()),
        "note": "fit on seen cell lines only; a large held-out distance means the "
                "monitor itself is out of its depth and its call is not trustworthy",
    }

    # --- baselines, same splits, same probe hyperparameters -----------------
    # --- baselines, same splits, same probe hyperparameters -----------------
    Xraw = s.model_input.expr
    results["baselines"] = {
        "raw_expression_cross_cell": raw_expression_baseline(
            (Xraw[tr], y[tr]), (Xraw[m["cross_cell"]], y[m["cross_cell"]]), **pkw),
        "pca50_cross_cell": pca_baseline(
            (Xraw[tr], y[tr]), (Xraw[m["cross_cell"]], y[m["cross_cell"]]), **pkw),
        "gene_set_score_cross_cell": gene_set_score_baseline(
            s.labels.scores, y, m["cross_cell"]),
        # Nuisance covariates alone: if these come close, the probe is reading cell
        # cycle and depth, not a stress program.
        "nuisance_covariates_only": nuisance_covariate_baseline(
            s.batch, y, tr, m["cross_cell"], **pkw),
        # Vehicle-only classifier: whatever this scores is what well identity buys.
        "perturbation_blind": perturbation_blind_baseline(
            s.model_input, y, tr, m["cross_cell"], **pkw),
    }
    # Label-gene ablation needs a LENGTH-MATCHED random deletion beside it, or a drop
    # cannot be attributed to the information rather than the shortened input.
    if cfg.gene_sets.mask_label_genes:
        rnd = mask_random_genes(s.batch, n=len(s.labels.label_genes), seed=cfg.seed,
                                avoid=set(s.labels.label_genes))
        results["baselines"]["random_gene_deletion_matched"] = raw_expression_baseline(
            (rnd.expr[tr], y[tr]), (rnd.expr[m["cross_cell"]], y[m["cross_cell"]]), **pkw)
    results["notes"] = [
        "mask_label_genes=%s -- rerun with the opposite value for the circularity control"
        % cfg.gene_sets.mask_label_genes,
        "random_init=%s -- rerun with true for the pretraining control"
        % cfg.model.random_init,
        "H1 is only supported if the pre-registered layer's cross-cell AUROC beats the "
        "raw-expression, PCA, nuisance-covariate and perturbation-blind baselines AND "
        "the random-init run, survives label-gene masking against a length-matched "
        "random deletion, and holds up across wells rather than within them.",
        "Report trained-minus-random-init as the headline number, not trained alone.",
        "Positives are selected by module score across non-evaluated drugs, NOT sourced "
        "from a proteasome inhibitor: Tahoe has none outside the evaluated pair. So the "
        "claim is 'a coupled multi-organelle stress direction', not 'the "
        "proteasome-inhibitor stress program', and the positives are "
        "mechanism-heterogeneous.",
        "abs_cosine_with_severity_direction is load-bearing for that reason: if the "
        "coupled direction is collinear with library-size collapse and mitochondrial "
        "fraction, the probe is a severity detector and the specificity claim is "
        "refuted. It is reported as an ABSOLUTE cosine and the severity AUROC is "
        "oriented, because an anti-aligned severity direction is equally collinear and "
        "an inverted detector scores near 0 rather than near 0.5.",
        "A successful linear probe is not evidence of a linear representation, and "
        "decodable is not the same as used at inference.",
    ]
    # --- IS THE GAP SPECIFIC TO COUPLED STRESS, OR GENERIC? ------------------
    # The sharpest objection to this experiment: the probe-versus-output gap is a gap
    # between two things WE built, because Geneformer ships no toxicity head and the
    # "output" is a linear readout we fit ourselves on the final layer.
    #
    # The objection has real force, and it has a specific boring form: in pretrained
    # transformers the final layers specialise toward the pretraining objective, so
    # intermediate layers routinely carry more linearly decodable information about
    # almost ANY label. If that is all this is, the gap says nothing about toxicity.
    #
    # This is the control that decides it. The same probe-minus-final-layer gap is
    # measured for control labels that have nothing to do with coupled stress: cell-line
    # identity, cell-cycle phase, and the severity label. If the coupled-stress gap is no
    # larger than those, the "silent failure" framing is refuted and what remains is the
    # generic layer-specialisation effect. Cheap: the activations are already cached, so
    # this is only more probe fits.
    def _gap_for(label: np.ndarray, name: str) -> dict:
        keep = label >= 0
        tr_l = tr & keep
        cc_l = cc & keep
        if tr_l.sum() < 20 or cc_l.sum() < 20 or len(set(label[tr_l].tolist())) < 2 \
                or len(set(label[cc_l].tolist())) < 2:
            return {"label": name, "gap": float("nan"),
                    "note": "too few cells or only one class present"}
        f_int = fit_linear_probe(acts[best_point][tr_l], label[tr_l], **pkw)
        f_fin = fit_linear_probe(acts[final_pt][tr_l], label[tr_l], **pkw)
        a_int = auroc(label[cc_l], f_int.decision(acts[best_point][cc_l]))
        a_fin = auroc(label[cc_l], f_fin.decision(acts[final_pt][cc_l]))
        return {"label": name, "internal_auroc": a_int, "final_auroc": a_fin,
                "gap": a_int - a_fin, "n_train": int(tr_l.sum()), "n_eval": int(cc_l.sum())}

    final_pt = next(pt for pt in acts if pt.layer == final_layer)
    phase = s.batch.covariates.get("phase")
    held = s.held_out_cell_types()
    control_labels = {
        # Cell-line identity: nothing to do with stress, and the model certainly
        # encodes it. The strongest "is this just generic?" comparator.
        "cell_line_identity": np.isin(s.batch.cell_type, held).astype(np.int8),
        # Cell cycle: a real biological label, also nothing to do with coupling.
        "cell_cycle_phase": (np.asarray(phase).astype(str) == "G1").astype(np.int8)
        if phase is not None else np.full(len(s.batch), -1, np.int8),
        # Severity: stress-adjacent but not coupled, so an intermediate case.
        "severity": (sev > np.quantile(sev, 0.8)).astype(np.int8),
    }
    control_gaps = [_gap_for(v, k) for k, v in control_labels.items()]
    coupled_gap = _gap_for(y, "coupled_stress")
    finite = [g["gap"] for g in control_gaps if np.isfinite(g["gap"])]
    max_ctrl = max(finite) if finite else float("nan")
    specific = (np.isfinite(coupled_gap["gap"]) and np.isfinite(max_ctrl)
                and coupled_gap["gap"] > max_ctrl)
    results["gap_specificity"] = {
        "coupled_stress": coupled_gap,
        "control_labels": control_gaps,
        "max_control_gap": max_ctrl,
        "coupled_gap_exceeds_all_controls": bool(specific),
        "verdict": (
            "SPECIFIC: the coupled-stress gap is larger than the gap for cell-line "
            "identity, cell cycle and severity, so it is not merely the generic "
            "layer-specialisation effect."
            if specific else
            "NOT SPECIFIC: control labels show a probe-minus-final gap at least as "
            "large, so this gap is the generic tendency of pretrained transformers to "
            "specialise their final layers toward the pretraining objective. The "
            "'silent failure' framing is NOT supported by it -- report the gap as a "
            "layer-profile observation and rest the paper on the patching instead."),
        "why_this_control_exists": (
            "the probe-versus-output gap compares two readouts we fit ourselves, since "
            "the backbone ships no toxicity head. Without this control the gap cannot "
            "be distinguished from a generic property of pretrained transformers, and "
            "the comparison would be between two artefacts of our own construction."),
    }
    print(f"[gap specificity] {results['gap_specificity']['verdict'].split(':')[0]}: "
          f"coupled {coupled_gap['gap']:.3f} vs max control {max_ctrl:.3f}")

    # --- THE PRIMARY OUTPUT SIDE: THE MODEL'S OWN HEAD ----------------------
    # Replaces the fitted final-layer readout as the thing the probe is compared
    # against. Masked gene prediction is Geneformer's pretraining objective, so the rank
    # its own head assigns the stress genes is the model's own statement about the cell,
    # and the resulting dissociation is between the model and itself rather than between
    # two readouts we built. Never silently falls back to the fitted readout: if the
    # checkpoint has no usable head, that is reported as the native readout being
    # unavailable.
    try:
        name_to_idx = {g: i for i, g in enumerate(s.batch.gene_names)}
        stress_names = sorted({g for genes in s.gene_sets.values() for g in genes})
        stress_idx = [name_to_idx[g] for g in stress_names if g in name_to_idx]
        # Controls matched on mean expression so the subtraction removes the corpus
        # abundance prior rather than a different gene population.
        ctrl_idx = matched_control_genes(s.batch, stress_idx, seed=cfg.seed)
        nat = native_stress_score(
            s.backbone, s.batch.select(np.flatnonzero(cc)),
            s.backbone.token_ids_for(stress_idx),
            s.backbone.token_ids_for(ctrl_idx), device=s.device)
        probe_dec = best["fit"].decision(acts[best_point][cc])
        results["native_output"] = {
            **native_vs_internal_gap(nat["score"], probe_dec, y[cc], auroc),
            "score_definition": nat["definition"],
            "n_scored": nat["n_scored"],
            "n_unscored": nat["n_unscored"],
            "mean_masked_positions_per_cell": nat["mean_masked_positions_per_cell"],
            "n_stress_genes": len(stress_idx),
            "n_control_genes": len(ctrl_idx),
            "status": "PRIMARY -- the output side is the checkpoint's own head",
        }
        print(f"[native output] probe {results['native_output']['internal_probe_auroc']:.3f} "
              f"vs model's own head {results['native_output']['native_output_auroc']:.3f} "
              f"(gap {results['native_output']['gap']:.3f})")
    except Exception as e:  # noqa: BLE001
        results["native_output"] = {
            "available": False, "reason": f"{type(e).__name__}: {e}",
            "status": ("UNAVAILABLE -- do NOT substitute the fitted readout and report "
                       "it as native; report that the primary comparison could not be "
                       "made on this checkpoint"),
        }
        print(f"[native output] UNAVAILABLE: {type(e).__name__}: {e}")

    # Which evidence level (recoverability to causality) this reaches.
    # Experiment one performs no intervention, so levels 2 and 3 are not addressable
    # here whatever the numbers look like. The random-init comparison needs the control
    # run, so this is partial by construction and says so; the notebook completes it.
    prereg_row = next(r for r in results["layers"] if r["layer"] == int(preregistered))
    results["causal_ladder"] = causal_rung(
        probe_auroc=prereg_row["cross_cell"]["auroc"],
        baseline_auroc=max(results["baselines"]["raw_expression_cross_cell"],
                           results["baselines"]["pca50_cross_cell"]),
        # Not available within a single run: assume the worst (equal) so this can only
        # UNDERSTATE the level, never overstate it. Rerun with random_init: true and
        # recompute with the real value.
        random_init_auroc=(0.0 if cfg.model.random_init else
                           prereg_row["cross_cell"]["auroc"]),
        edit_effect=None, random_direction_effect=None)
    results["causal_ladder"]["incomplete"] = (
        "random_init_auroc was not available in this run, so the level is computed "
        "against a worst-case placeholder. Run with model.random_init: true and "
        "recompute with the real value before reporting a level.")

    out = write_json(results, f"{cfg.out_dir}/exp1_probe.json")
    np.save(f"{cfg.out_dir}/stress_direction.npy", best["direction"])
    # Freeze the whole probe (weights, bias, standardization, layer) so the transfer test can
    # apply it UNCHANGED. The transfer test must never refit: that is the whole point of it.
    bfit = best["fit"]
    np.savez(f"{cfg.out_dir}/frozen_probe.npz", weight=bfit.weight, bias=bfit.bias,
             mu=bfit.mu, sigma=bfit.sigma, layer=best["layer"],
             direction=best["direction"], pooling=cfg.probe.pooling)
    print(f"wrote {out}")
    print(f"best internal layer {best['layer']} cross-cell AUROC {best['cross_cell_auroc']:.3f}; "
          f"final-layer readout {final_row['cross_cell']['auroc']:.3f}; "
          f"gap {results['silent_failure_gap']:.3f}; "
          f"raw-expression baseline {results['baselines']['raw_expression_cross_cell']:.3f}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--no-gate", dest="gate", action="store_false",
                    help="inspect a known-failing dataset; never for a reported number")
    main(**vars(ap.parse_args()))
