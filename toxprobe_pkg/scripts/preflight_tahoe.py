"""Preflight for the Tahoe analysis. Runs on CPU, needs no checkpoint, and can refute the
experiment before any compute is spent.

Order matters, and it is the order of cheapness:

  1. What is in the files at all (schema, row counts, the sparse layout).
  2. Which drugs exist, under which spelling. This is the step that found MG-132 and
     epoxomicin to be absent from Tahoe, which broke the original label design.
  3. Per-gene direction check for the evaluated pair. Run BEFORE any set score is
     trusted: a set whose genes move in opposite directions under the two drugs averages
     to nothing, and a mean-of-set score hides that completely.
  4. Axis independence. If the three axes are one variable, "coupled" is one axis
     counted three times.
  5. Escaper fraction per cell line. 84-85% of drug-treated cells mount no measurable
     transcriptional response in sci-Plex, and the programs predicting escape are
     cell-line specific (cross-line r <= 0.19). So a high escaper fraction means most
     module-score positives are noise AND supplies an alternative explanation for
     cross-cell-line transfer failure that has nothing to do with the representation.
  6. The coupled-cell census. The gate: are there enough coupled positives, from drugs
     outside the evaluated pair, in enough cell lines to hold some out?

Any of 3-6 can end the experiment, and each ending is a reportable finding rather than a
failure. Nothing here touches a GPU or downloads a checkpoint.

Usage:
    python scripts/preflight_tahoe.py --config configs/tahoe100m.yaml --out runs/tahoe
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from toxprobe.config import Config                                    # noqa: E402
from toxprobe.data.direction_report import concordance                # noqa: E402
from toxprobe.data.escapers import escaper_report                     # noqa: E402
from toxprobe.data.gene_sets import (arm_report, arm_sets,                # noqa: E402
                                     consensus_axis_sets, jaccard_overlap,
                                     load_gene_sets)
from toxprobe.data.label_feasibility import (COUPLED_CANDIDATES,      # noqa: E402
                                             arm_coupling_report,
                                             axis_independence,
                                             conditions_vs_floor,
                                             coupled_cell_census,
                                             auto_holdout_cell_types,
                                             dmso_noise_floor,
                                             gate_summary_table,
                                             severity_cosines)
from toxprobe.data.real_adapters import TAHOE_SAMPLES                 # noqa: E402
from toxprobe.data.tahoe_real import (DRUG_ALIASES, TahoeSelection,   # noqa: E402
                                      TahoeSparseAdapter, describe_schema,
                                      resolve_drug_names)


def _j(obj, path):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    p.write_text(json.dumps(obj, indent=2, default=default))
    return p


def main(config: str, out: str, max_cells_per_group: int | None = None) -> dict:
    cfg = Config.load(config)
    d = cfg.data
    paths = (d.expression_path, d.obs_path, d.gene_meta_path)
    if not all(paths):
        raise SystemExit(
            "set data.expression_path, data.obs_path and data.gene_meta_path in "
            f"{config}. Point them at local parquet; do not stream the 100M-row table "
            "per experiment.")
    report: dict = {"config": config}

    # --- 1. schema -------------------------------------------------------
    print("[1/9] schema")
    report["schema"] = describe_schema(*paths)
    for name, info in report["schema"].items():
        print(f"  {name}: {info['n_rows']:,} rows, {len(info['columns'])} columns")

    # --- 2. drugs --------------------------------------------------------
    print("[2/9] drug names")
    wanted = sorted(set(list(DRUG_ALIASES) +
                        [x for v in COUPLED_CANDIDATES.values() for x in v]))
    res = resolve_drug_names(d.obs_path, wanted, aliases=DRUG_ALIASES)
    report["drugs"] = res
    pair = [x for t in d.twin_drugs for x in res["resolved"].get(t, [])]
    ctrl = [x for c in d.controls for x in res["resolved"].get(c, [])]
    print(f"  {res['all_drugs_seen']} distinct drug spellings in the selected samples")
    print(f"  evaluated pair resolves to: {pair}")
    print(f"  vehicle resolves to: {ctrl}")
    missing_pi = [x for x in ("MG-132", "epoxomicin", "lactacystin")
                  if not res["resolved"].get(x)]
    report["no_non_evaluated_proteasome_inhibitor"] = len(missing_pi) == 3
    if len(missing_pi) == 3:
        print("  NOTE: no proteasome inhibitor outside the evaluated pair "
              f"({missing_pi} all absent). Positives are therefore selected by module "
              "score across non-evaluated drugs; the claim is 'a coupled "
              "multi-organelle stress direction', not 'the proteasome-inhibitor "
              "stress program'.")
    if not pair:
        raise SystemExit(f"neither of {d.twin_drugs} is in this data; nothing to evaluate")
    if not ctrl:
        raise SystemExit(
            "no vehicle arm resolved, so the robust-z thresholds have no reference. "
            f"Tried {[a for c in d.controls for a in DRUG_ALIASES.get(c, [c])]}; add the "
            "real spelling to DRUG_ALIASES.")

    # --- load the cells --------------------------------------------------
    print("[*] loading cells")
    sel = TahoeSelection(
        samples=list(d.replication_arm_samples()) + list(TAHOE_SAMPLES),
        max_cells_per_group=max_cells_per_group or d.max_cells_per_group,
        # Nothing here touches a backbone, and meta["raw_counts"] is read only by
        # geneformer_tokenize.rank_encode, so carrying a second full-size copy of the
        # dense matrix through the gate buys nothing. Saves n_cells * n_genes * 4 bytes.
        keep_raw_counts=False,
        # Tahoe rows are 97.7% zeros, so the dense matrix is mostly padding: 9.6 GB at
        # the floor cap where the real numbers are 0.44 GB. TOXPROBE_MEMMAP_DIR puts
        # that padding in a file and leaves only the pages a computation touches
        # resident, which is what lets the gate run at the config's own cap without a
        # high-memory machine. Verified to give bitwise identical values, scores and
        # directions (run_local/step21_verify_memmap.py). Unset keeps it in RAM.
        memmap_dir=os.environ.get("TOXPROBE_MEMMAP_DIR") or None,
        seed=cfg.seed)
    batch = TahoeSparseAdapter(*paths, selection=sel).load()
    print(f"  {len(batch):,} cells, {len(batch.gene_names):,} genes, "
          f"{len(set(batch.cell_type.tolist()))} cell lines, "
          f"{len(set(batch.well.tolist()))} wells")
    report["data"] = {
        "n_cells": len(batch),
        "n_genes": len(batch.gene_names),
        "cell_lines": sorted(set(batch.cell_type.tolist())),
        "wells": sorted(set(batch.well.tolist())),
        "drugs": sorted(set(batch.drug.tolist())),
        "gene_index_source": batch.meta["gene_index_source"],
        "sentinel_rows_stripped": batch.meta["sentinel_rows_stripped"],
        "n_cells_dropped_no_expression": batch.meta["n_cells_dropped_no_expression"],
    }

    gene_sets = load_gene_sets(cfg) if cfg.gene_sets.source != "builtin_placeholder" \
        else consensus_axis_sets()
    present = {k: [g for g in v if g in set(batch.gene_names)]
               for k, v in gene_sets.items()}
    report["gene_sets"] = {
        "requested": gene_sets, "present_in_data": present,
        "n_present": {k: len(v) for k, v in present.items()},
        "jaccard": jaccard_overlap(gene_sets),
    }
    thin = [k for k, v in present.items() if len(v) < 3]
    if thin:
        print(f"  WARNING: axes {thin} have under 3 genes present; the design's own "
              "threshold is ~5 genes an axis, below which the score is noise")

    # --- 3. per-gene direction check -------------------------------------
    print("[3/9] per-gene direction check (before trusting any set score)")
    try:
        report["concordance"] = concordance(
            batch, present, pair[0], pair[1] if len(pair) > 1 else pair[0],
            control_drugs=tuple(ctrl))
        for k, v in report["concordance"].items():
            print(f"  {k}: concordance {v['concordance']:.2f} over {v['n_genes']} genes "
                  f"-- {v['verdict'].split(':')[0]}")
    except ValueError as e:
        report["concordance"] = {"error": str(e)}
        print(f"  could not run: {e}")

    # --- 4. axis independence --------------------------------------------
    print("[4/9] axis independence")
    report["axis_independence"] = axis_independence(batch, present, seed=cfg.seed)
    print(f"  mean off-diagonal r = "
          f"{report['axis_independence']['mean_offdiagonal']:.2f} -- "
          f"{report['axis_independence']['verdict'].split(':')[0]}")

    # --- 5. escapers -----------------------------------------------------
    print("[5/9] escaper fraction (the confound that explains transfer failure)")
    esc = escaper_report(batch, control_drugs=tuple(ctrl),
                         twin_drugs=tuple(d.twin_drugs))
    report["escapers"] = esc
    print(f"  {esc['verdict']}")
    if esc["escaper_fraction_range_across_lines"]:
        lo, hi = esc["escaper_fraction_range_across_lines"]
        print(f"  per-cell-line range: {lo:.1%} to {hi:.1%}")
    for line, v in sorted(esc["per_cell_line"].items(),
                          key=lambda kv: -(kv[1]["escaper_fraction"] or 0))[:8]:
        print(f"    {line}: {v['escaper_fraction']:.1%} escapers, "
              f"{v['n_responders']} responders of {v['n_treated_scored']}")

    # --- 6. the gate -----------------------------------------------------
    print("[6/9] coupled-cell census (THE GATE)")
    census = coupled_cell_census(
        batch, present, z_high=cfg.gene_sets.z_high, z_low=cfg.gene_sets.z_low,
        control_drugs=tuple(ctrl), exclude_drugs=tuple(pair),
        min_positives=cfg.gene_sets.min_coupled_positives,
        min_cell_lines=cfg.gene_sets.min_cell_lines_with_positives, seed=cfg.seed)
    report["gate"] = census
    print(f"  {census['verdict']}")
    for drug in census["usable_drugs"][:10]:
        v = census["per_drug"][drug]
        print(f"    {drug}: {v['n_coupled_positive']} positives / {v['n_cells']} cells "
              f"in {v['n_cell_lines_with_positives']} lines")
    report["proceed"] = census["verdict"].startswith("OK")

    # --- 7. the four arms, scored SEPARATELY -----------------------------
    # Never summed: HSPA5 flips sign between the two drugs in 7 of 9 matched
    # conditions, so a composite partly cancels. The severity baseline's cosine against
    # each arm comes with them, because "elevated on every arm" may just mean "dying".
    print("[7/9] arm scores (ER/UPR, NRF2 oxidative, mitochondrial, HSP control)")
    arms = arm_sets()
    report["arms"] = arm_report(batch, arms, seed=cfg.seed)
    for name, v in report["arms"]["arms"].items():
        print(f"  {name:<18}{v['n_genes_present']}/{v['n_genes_requested']} genes present"
              + (f", mean {v['mean']:+.3f}" if v["mean"] is not None else ""))
    if report["arms"]["thin_arms"]:
        print(f"  WARNING: arms {report['arms']['thin_arms']} have under 3 genes "
              "present; their scores are noise")
    report["severity_cosines"] = severity_cosines(batch, arms, seed=cfg.seed)
    for name, v in report["severity_cosines"]["per_arm"].items():
        print(f"  |cos| with severity: {name:<18}{v['abs_cosine']:.3f}  {v['reading']}")

    # --- 8. the empirical DMSO noise floor -------------------------------
    print("[8/9] empirical DMSO noise floor, from our own vehicle wells")
    floor = dmso_noise_floor(batch, arms, control_drugs=tuple(ctrl), seed=cfg.seed)
    report["dmso_noise_floor"] = floor
    print(f"  {floor['verdict']}")
    cond = None
    if floor["scorable"]:
        cond = conditions_vs_floor(batch, floor, arms, control_drugs=tuple(ctrl),
                                   seed=cfg.seed)
        report["conditions_vs_floor"] = cond
        for arm, f in floor["floor_ratio_per_arm"].items():
            c = cond["per_arm"][arm]
            print(f"    {arm:<18}floor x{f:.2f}, clearing "
                  f"{c['fraction_clearing']:.1%} of {c['n_conditions_scored']} conditions")

    # --- 9. ER vs mitochondrial coupling ---------------------------------
    print("[9/9] ER vs mitochondrial coupling, partialling out the generic HSP arm")
    coupling = arm_coupling_report(batch, arms, seed=cfg.seed)
    report["arm_coupling"] = coupling
    if coupling.get("available"):
        p_ = coupling["pooled"]
        print(f"  pooled r(ER,mito) = {p_['r_er_mito']:+.3f}; partial | HSP = "
              f"{p_['partial_r_er_mito_given_hsp']:+.3f}")
        print(f"  {coupling['verdict']}")
    else:
        print(f"  not computed: {coupling.get('reason')}")

    # --- the printed table ----------------------------------------------
    if d.cross_cell_cell_types:
        held = list(d.cross_cell_cell_types)
    elif d.cross_cell_mode == "auto_holdout":
        held = auto_holdout_cell_types(sorted(set(batch.cell_type.tolist())),
                                       d.cross_cell_frac)
    else:
        held = list(d.vascular_cell_types)
    table = gate_summary_table(
        batch, held_out_cell_types=held, twin_drugs=pair, control_drugs=ctrl,
        replication_samples=d.replication_arm_samples(), escapers=esc, floor=floor,
        floor_conditions=cond, coupling=coupling,
        severity=report["severity_cosines"])
    report["gate_summary_table"] = table
    print()
    print(table["render"])
    print()

    p = _j(report, f"{out}/preflight.json")
    print(f"\nwrote {p}")
    print("PROCEED" if report["proceed"] else "DO NOT PROCEED -- report the gate result")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tahoe100m.yaml")
    ap.add_argument("--out", default="runs/tahoe")
    ap.add_argument("--max-cells-per-group", type=int, default=None)
    a = ap.parse_args()
    main(a.config, a.out, a.max_cells_per_group)
