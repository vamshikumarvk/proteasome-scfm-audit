"""Can the coupled label be built from this data at all? Answer before spending compute.

Why this module exists. The design required the probe's coupled-stress positives to come
from a proteasome inhibitor that is NOT one of the two being evaluated -- MG-132 or
epoxomicin -- so that the evaluated pair stays out of distribution. Checked 2026-12-08:
Tahoe-100M contains no proteasome inhibitor other than bortezomib, ixazomib and ixazomib
citrate. A search of the targets column for PSMB returns exactly those three. So the
positives cannot be sourced by drug identity, and the design's own refutation condition
("without a non-twin coupled inducer the probe is untrainable") is live.

The replacement, and why it is defensible. Experiment one's claim is cross-tissue
generalisation of a coupled-stress direction. Its binding constraint is that CELL LINES
are held out of probe training, not that drugs are -- the drug hold-out was protecting
the twin-drug contrast and the patching experiment, which are different claims. So the
positives are selected by the module score across all non-evaluated drugs, and the data
decides which compounds produce coupled cells. Bortezomib and ixazomib still never enter
probe training, so the twin evaluation remains out of distribution.

Two costs that must travel with every number this produces:
  1. The positives are mechanism-heterogeneous, so the claim is "a coupled
     multi-organelle stress direction", NOT "the proteasome-inhibitor stress program".
  2. Selecting cells that are high on all three axes may be selecting cells that are
     dying. `severity_label` and the cosine against it are what test that, and if the
     coupled direction is collinear with generic severity then the specificity claim is
     refuted. That is a result, not a problem to tune away.

`coupled_cell_census` is the gate. It is expression arithmetic -- no model, no GPU -- so
it runs in minutes and can refute the experiment before any activation is extracted.
"""
from __future__ import annotations

import numpy as np

from .gene_sets import arm_scores, arm_sets, coupled_stress_labels, score_gene_set
from .interface import CellBatch

# Non-proteasome compounds that plausibly induce stress on all three axes from a single
# agent, best first. HSP90 inhibition is the closest mechanistic substitute available:
# client-protein misfolding drives the HSF1 proteotoxic arm, the ISR and ROS together,
# which is three axes from one compound without touching the proteasome.
#
# Presence in any given dataset is UNVERIFIED. `coupled_cell_census` reports which of
# these actually yield coupled cells, which is the only thing that matters.
COUPLED_CANDIDATES: dict[str, list[str]] = {
    # Pimitespib (TAS-116) is the ONLY compound annotated to HSP90 in Tahoe's drug
    # metadata, checked 2026-12-08. The rest are listed because the annotation may be
    # incomplete and they are worth a by-name check -- but a training set resting on a
    # single compound cannot carry the positives alone, so HSP90 is a contributor here,
    # not the plan.
    "hsp90_inhibitor": ["pimitespib", "TAS-116", "tanespimycin", "17-AAG", "17-DMAG",
                        "alvespimycin", "geldanamycin", "radicicol", "ganetespib",
                        "luminespib", "NVP-AUY922", "onalespib", "AT13387"],
    # Secondary coupling at high dose: ER stress propagates to ROS through
    # CHOP -> ERO1a -> IP3R1, so a top-dose ER stressor may clear all three axes even
    # though its primary action is one axis. This is the mechanism the literature memo
    # already relies on, so it is a prediction rather than a hope -- but it is still a
    # prediction, and the census is what tests it.
    "er_stressor_high_dose": ["tunicamycin", "thapsigargin", "brefeldin A", "eeyarestatin"],
    "mito_stressor_high_dose": ["rotenone", "antimycin A", "menadione", "oligomycin",
                                "CCCP", "FCCP", "elesclomol"],
    # Translation and chaperone stress, a further arm worth looking for.
    "translation_stress": ["homoharringtonine", "omacetaxine", "cycloheximide",
                           "emetine", "narciclasine"],
    "hdac_inhibitor": ["vorinostat", "panobinostat", "romidepsin", "belinostat"],
}


def coupled_cell_census(batch: CellBatch, gene_sets: dict[str, list[str]],
                        z_high: float = 1.5, z_low: float = 0.5,
                        control_drugs=("DMSO", "untreated", "vehicle"),
                        exclude_drugs=(), min_positives: int = 200,
                        min_cell_lines: int = 4, seed: int = 0) -> dict:
    """Count coupled-positive cells per drug, and say whether the label is realisable.

    This is a falsification gate, so it is deliberately blunt: it returns a verdict
    string, and `"UNTRAINABLE"` means stop and escalate rather than relax the label.

    `exclude_drugs` should hold the evaluated pair. Their coupled counts are still
    REPORTED -- that comparison is informative, because if only the evaluated drugs
    produce coupled cells then the coupled state is inseparable from the drugs being
    tested, and no amount of relabelling fixes that.
    """
    labels = coupled_stress_labels(batch, gene_sets, z_high=z_high, z_low=z_low,
                                   control_drugs=control_drugs, seed=seed)
    y = labels.y
    excl = set(exclude_drugs)
    per_drug: dict[str, dict] = {}
    for d in np.unique(batch.drug):
        m = batch.drug == d
        n_pos = int((y[m] == 1).sum())
        per_drug[str(d)] = {
            "n_cells": int(m.sum()),
            "n_coupled_positive": n_pos,
            "n_clean_negative": int((y[m] == 0).sum()),
            "n_dropped_middle": int((y[m] == -1).sum()),
            "coupled_rate": n_pos / max(1, int(m.sum())),
            "excluded_from_training": str(d) in excl,
            "n_cell_lines_with_positives": int(len(np.unique(
                batch.cell_type[m & (y == 1)]))),
        }
    usable = {k: v for k, v in per_drug.items()
              if not v["excluded_from_training"] and v["n_coupled_positive"] > 0}
    n_usable_pos = sum(v["n_coupled_positive"] for v in usable.values())
    # Cell lines matter as much as cells: a coupled label that fires in one cell line
    # cannot support a cross-cell-line transfer claim however many cells it covers.
    lines = np.unique(batch.cell_type[(y == 1) & ~np.isin(batch.drug, list(excl))])
    if n_usable_pos == 0:
        verdict = ("UNTRAINABLE: no non-evaluated drug produces a single coupled cell. "
                   "The coupled label is not realisable in this dataset. Do NOT fall "
                   "back to a single-axis label without saying that the coupling claim "
                   "has been dropped, and do not train on the evaluated pair.")
    elif n_usable_pos < min_positives:
        verdict = (f"UNDERPOWERED: only {n_usable_pos} coupled positives from "
                   f"non-evaluated drugs (wanted >= {min_positives}). A probe fit here "
                   "will have CIs too wide to separate from the baselines.")
    elif len(lines) < min_cell_lines:
        verdict = (f"UNTRANSFERABLE: coupled positives appear in only {len(lines)} cell "
                   f"line(s) ({list(lines)}). Cross-cell-line transfer needs positives "
                   "in enough lines to hold some out; this cannot support experiment "
                   "one's claim even though a probe would fit.")
    else:
        verdict = (f"OK: {n_usable_pos} coupled positives across {len(lines)} cell lines "
                   "from non-evaluated drugs.")
    return {
        "verdict": verdict,
        "n_usable_positives": n_usable_pos,
        "n_cell_lines_with_usable_positives": int(len(lines)),
        "cell_lines_with_usable_positives": [str(x) for x in lines],
        "usable_drugs": sorted(usable, key=lambda k: -usable[k]["n_coupled_positive"]),
        "per_drug": per_drug,
        "axis_scores_summary": {
            k: {"mean": float(np.mean(v)), "sd": float(np.std(v))}
            for k, v in labels.scores.items()},
        "note": ("Expression arithmetic only -- no model and no GPU. Run this before "
                 "extracting activations; it can refute experiment one in minutes."),
    }


def auto_holdout_cell_types(lines, frac: float) -> list[str]:
    """Deterministic, seed-independent cell-line hold-out: the last `frac` of the lines
    in sorted order. A seeded shuffle would look more principled and be harder to
    reproduce from the config alone. Defined once here because the preflight's gate summary table
    has to report the same split the experiment will use; experiments/common.py imports
    it from here so the two cannot drift.
    """
    lines = sorted(str(x) for x in lines)
    n = max(1, int(round(len(lines) * frac)))
    return lines[-n:]


def severity_label(batch: CellBatch) -> np.ndarray:
    """A generic "this cell is in trouble" score, built from QC covariates alone.

    Deliberately carries no stress-gene information: library-size collapse and a rising
    mitochondrial fraction are what a dying or badly stressed cell looks like in any
    scRNA-seq dataset, whatever the mechanism.

    This exists because the coupled label is now selected by score rather than by drug,
    which introduces a confound the drug-based design did not have: "elevated on all
    three stress axes" may simply mean "dying". If the coupled probe's direction is
    collinear with this one, the probe is a severity detector wearing a coupled-stress
    label, and experiment one's specificity claim is refuted.

    Returned as a robust z within cell_type x plate, so it is comparable to the axis
    scores and not driven by between-line differences in sequencing depth.
    """
    n = len(batch)
    parts = []
    for key, sign in (("gene_count", -1.0), ("tscp_count", -1.0), ("pcnt_mito", +1.0)):
        v = batch.covariates.get(key)
        if v is None:
            continue
        parts.append(sign * np.asarray(v, dtype=np.float64))
    if not parts:
        # No QC covariates: fall back to the expression matrix's own library size, which
        # is the same quantity measured from the data rather than read from metadata.
        parts.append(-np.asarray(batch.expr.sum(axis=1), dtype=np.float64))
    strata = np.char.add(np.char.add(batch.cell_type.astype(str), "|"),
                         batch.plate.astype(str))
    out = np.zeros(n, dtype=np.float32)
    for raw in parts:
        z = np.zeros(n, dtype=np.float64)
        for s in np.unique(strata):
            m = strata == s
            med = np.median(raw[m])
            mad = 1.4826 * np.median(np.abs(raw[m] - med))
            z[m] = (raw[m] - med) / (mad if mad > 1e-9 else (raw[m].std() + 1e-9))
        out += z.astype(np.float32)
    return out / len(parts)


def axis_independence(batch: CellBatch, gene_sets: dict[str, list[str]],
                      seed: int = 0) -> dict:
    """Pairwise correlation between the axis scores.

    The coupled label claims three axes fire TOGETHER. If the axes are already near-
    perfectly correlated across all cells, "all three elevated" is one axis counted
    three times and the coupling framing adds nothing. The literature expects roughly
    two to three factors, so correlations around 0.4-0.7 are the healthy case; above
    ~0.9 the label should be reported as single-factor.
    """
    union = sorted({g for gs in gene_sets.values() for g in gs})
    scores = {k: score_gene_set(batch, g, seed=seed, exclude_genes=set(union))
              for k, g in gene_sets.items()}
    keys = sorted(scores)
    corr = {a: {b: float(np.corrcoef(scores[a], scores[b])[0, 1]) for b in keys}
            for a in keys}
    off = [corr[a][b] for i, a in enumerate(keys) for b in keys[i + 1:]]
    return {
        "correlation": corr,
        "mean_offdiagonal": float(np.mean(off)) if off else float("nan"),
        "verdict": ("single-factor: the axes are nearly the same variable, so report "
                    "this as one stress axis and drop the coupling language"
                    if off and np.mean(off) > 0.9 else
                    "multi-factor: the axes carry partly independent variation"),
    }


# ---------------------------------------------------------------------------
# The four arms, scored separately, and the severity baseline beside them.
# ---------------------------------------------------------------------------


def _within_stratum_z(values: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Robust z within cell_type x plate, so between-line offsets do not drive a
    correlation that is meant to be about within-condition covariation."""
    out = np.zeros(values.shape[0], dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    for s in np.unique(strata):
        m = strata == s
        med = np.median(v[m])
        mad = 1.4826 * np.median(np.abs(v[m] - med))
        out[m] = (v[m] - med) / (mad if mad > 1e-9 else (v[m].std() + 1e-9))
    return out


def _strata(batch: CellBatch) -> np.ndarray:
    return np.char.add(np.char.add(batch.cell_type.astype(str), "|"),
                       batch.plate.astype(str))


def expression_direction(batch: CellBatch, score: np.ndarray,
                         max_block_bytes: int = 256 << 20) -> np.ndarray:
    """Per-gene direction of a per-cell score: the gene-wise correlation vector.

    This is the model-free stand-in for a probe direction, and it is what makes the
    severity cosine computable in the cheap gate -- before a checkpoint is downloaded.
    Centring is done WITHIN stratum for both sides, so the cosine is not inflated by
    between-cell-line mean differences that every direction would share.

    MEMORY. This used to build the whole centred matrix at float64 --
    `np.asarray(batch.expr, dtype=np.float64).copy()` -- which is 501.7 KB a cell on
    Tahoe's 62,710-gene axis, double the resident float32 matrix. `severity_cosines`
    calls this five times (the severity direction plus one per arm), so that transient
    set the gate's memory ceiling: ~128 GB at the cap of 150 cells per
    (sample, cell line), against ~43 GB for the float32 matrix it is derived from.

    Nothing here needs the matrix whole. Every step after centring is COLUMN-wise: the
    within-stratum mean is subtracted per gene, `X.T @ zc` is a per-gene dot product
    with zc, and `norm(X, axis=0)` is a per-gene norm. So the computation decomposes
    exactly over blocks of genes, and only one block is ever float64. float64 is kept
    for the accumulation, which was the numerical reason for the cast.

    `max_block_bytes` caps that one block, so peak extra memory is bounded by it
    (~256 MB) rather than growing with the gene axis. It changes no result.
    """
    strata = _strata(batch)
    z = _within_stratum_z(score, strata)
    zc = z - z.mean()
    zc_norm = np.linalg.norm(zc) + 1e-12

    expr = batch.expr
    n_cells, n_genes = expr.shape
    # Row indices per stratum, computed once instead of per gene block.
    stratum_rows = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    block = int(max_block_bytes // max(1, n_cells * 8))
    block = max(1, min(n_genes, block))

    num = np.empty(n_genes, dtype=np.float64)
    col_norm = np.empty(n_genes, dtype=np.float64)
    for j0 in range(0, n_genes, block):
        j1 = min(j0 + block, n_genes)
        Xb = np.asarray(expr[:, j0:j1], dtype=np.float64)
        for rows in stratum_rows:
            Xb[rows] -= Xb[rows].mean(axis=0, keepdims=True)
        num[j0:j1] = Xb.T @ zc
        col_norm[j0:j1] = np.linalg.norm(Xb, axis=0)
        del Xb

    denom = col_norm * zc_norm + 1e-12
    return (num / denom).astype(np.float32)


def severity_cosines(batch: CellBatch, arms: dict | None = None, seed: int = 0) -> dict:
    """Cosine between the severity baseline's direction and EACH arm's direction.

    The severity baseline carries no stress-gene information: it is library-size
    collapse plus mitochondrial fraction. A high absolute cosine means that arm is
    largely a dying-cell readout, which is a result about the label rather than a
    problem to tune away. Reported per arm and never averaged into one number, because
    the arms can differ: the mitochondrial arm is the one expected to be closest to
    severity, and knowing by how much is the point.
    """
    arms = arms or arm_sets()
    scores = arm_scores(batch, arms, seed=seed)
    sev = severity_label(batch)
    sev_dir = expression_direction(batch, sev)
    out = {}
    for name, sc in scores.items():
        d = expression_direction(batch, sc)
        c = float(d @ sev_dir / ((np.linalg.norm(d) * np.linalg.norm(sev_dir)) + 1e-12))
        out[name] = {"cosine": c, "abs_cosine": abs(c),
                     "reading": ("largely a severity readout" if abs(c) > 0.7 else
                                 "partly severity" if abs(c) > 0.4 else
                                 "mostly independent of severity")}
    return {
        "per_arm": out,
        "severity_definition": ("library-size collapse (gene_count, tscp_count, both "
                                "negatively signed) plus rising mitochondrial fraction; "
                                "no stress gene enters it"),
        "note": ("absolute cosine is what matters: an anti-aligned severity direction is "
                 "equally collinear. Directions are gene-wise correlation vectors "
                 "computed within cell_type x plate, so this runs in the cheap gate "
                 "with no model."),
    }


# ---------------------------------------------------------------------------
# The empirical DMSO noise floor, derived from our own vehicle wells.
# ---------------------------------------------------------------------------


def dmso_noise_floor(batch: CellBatch, arms: dict | None = None,
                     control_drugs=("DMSO",), n_splits: int = 200,
                     quantile: float = 0.95, min_half: int = 15,
                     seed: int = 0) -> dict:
    """How big an arm-score shift the vehicle cells produce on their own.

    Procedure, per (cell line x plate) stratum that has a vehicle arm and per arm:
    split the vehicle cells into random halves `n_splits` times and take
    |mean(A) - mean(B)|. The median of that null distribution is the stratum's UNIT, so
    every shift can be expressed as a ratio with no units; the floor is the `quantile`
    of the null ratios pooled over strata. A treated condition only counts as having
    moved when its ratio clears the floor.

    Two things this floor is NOT:

      * It is not a published constant. A value of 1.22 was attributed to Tran &
        Nguyen (bioRxiv 2026.10.02.754788v1) in the change list; that preprint is real
        -- "How many cells resolve a perturbation direction?", Tran Thai Huu Loc and
        Nguyen Thi Van -- but it reports per-cell noise variance "near 1.0" and a
        ~3,100-cell Tahoe DMSO pool, and contains no 1.22. So nothing here cites 1.22,
        and the floor below is ours.
      * It is not a between-well floor. The vehicle cells being split share a well, and
        cell lines sharing a well are not independent observations: about 35% of what
        two halves of a well share is not reproduced by a replicate well (Huang,
        arXiv:2611.01604). So this is a WITHIN-well floor and is optimistic. The
        cross-plate replication arm is what bounds the between-well part.
    """
    arms = arms or arm_sets()
    scores = arm_scores(batch, arms, seed=seed)
    strata = _strata(batch)
    is_ctrl = np.isin(batch.drug, list(control_drugs))
    rng = np.random.default_rng(seed)
    units: dict[str, dict[str, float]] = {}
    null_ratios: dict[str, list[float]] = {a: [] for a in scores}
    per_stratum: dict[str, dict] = {}
    for s in np.unique(strata):
        ref = np.flatnonzero((strata == s) & is_ctrl)
        if ref.size < 2 * min_half:
            continue
        per_stratum[str(s)] = {"n_vehicle_cells": int(ref.size)}
        for arm, sc in scores.items():
            v = np.asarray(sc, dtype=np.float64)[ref]
            draws = np.empty(n_splits)
            for i in range(n_splits):
                perm = rng.permutation(ref.size)
                half = ref.size // 2
                draws[i] = abs(v[perm[:half]].mean() - v[perm[half:2 * half]].mean())
            unit = float(np.median(draws))
            if unit <= 1e-12:
                continue
            units.setdefault(arm, {})[str(s)] = unit
            null_ratios[arm].extend((draws / unit).tolist())
            per_stratum[str(s)][arm] = {"unit_abs_shift": unit}
    floors = {a: (float(np.quantile(v, quantile)) if v else float("nan"))
              for a, v in null_ratios.items()}
    scorable = bool(units)
    return {
        "floor_ratio_per_arm": floors,
        "quantile": quantile,
        "n_splits": n_splits,
        "units_per_stratum": units,
        "per_stratum": per_stratum,
        "n_strata_with_vehicle_arm": len(per_stratum),
        "scorable": scorable,
        "verdict": ("OK: empirical floor derived from this dataset's own vehicle wells"
                    if scorable else
                    "NOT DERIVABLE: no cell line x plate stratum had at least "
                    f"{2 * min_half} vehicle cells, so there is no empirical floor and "
                    "no condition can be called 'moved'. Report this rather than "
                    "substituting a literature value."),
        "unverified_literature_value": (
            "1.22 was attributed to bioRxiv 2026.10.02.754788v1. Checked: that preprint "
            "exists but gives per-cell noise variance near 1.0 and no 1.22, so the "
            "number is NOT supported by its claimed source and is not used here."),
        "within_well_caveat": (
            "vehicle cells in one stratum share a well, and cell lines sharing a well "
            "are not independent (Huang, arXiv:2611.01604: ~35% of what two halves of a "
            "well share is not reproduced by a replicate well). This floor is therefore "
            "a within-well floor and optimistic."),
    }


def conditions_vs_floor(batch: CellBatch, floor: dict, arms: dict | None = None,
                        control_drugs=("DMSO",), min_cells: int = 20,
                        seed: int = 0) -> dict:
    """Per (cell line, drug, dose) condition: does its arm shift clear the DMSO floor?

    The condition is compared against the vehicle cells of its OWN cell line and plate,
    in the units `dmso_noise_floor` derived from those same vehicle cells. A condition
    with no vehicle arm on its plate is reported as unscorable, never as not moving.
    """
    arms = arms or arm_sets()
    scores = arm_scores(batch, arms, seed=seed)
    strata = _strata(batch)
    is_ctrl = np.isin(batch.drug, list(control_drugs))
    floors = floor.get("floor_ratio_per_arm", {})
    units = floor.get("units_per_stratum", {})
    rows: list[dict] = []
    for line in np.unique(batch.cell_type):
        for drug in np.unique(batch.drug[~is_ctrl]):
            for plate in np.unique(batch.plate):
                m = ((batch.cell_type == line) & (batch.drug == drug)
                     & (batch.plate == plate))
                if m.sum() < min_cells:
                    continue
                s = f"{line}|{plate}"
                ref = np.flatnonzero((strata == s) & is_ctrl)
                row = {"cell_line": str(line), "drug": str(drug), "plate": str(plate),
                       "n_cells": int(m.sum()),
                       "dose_uM": float(np.nanmedian(batch.dose[m])),
                       "n_vehicle_cells": int(ref.size)}
                if ref.size < min_cells:
                    row["scorable"] = False
                    row["why"] = "no vehicle arm of this cell line on this plate"
                    rows.append(row)
                    continue
                row["scorable"] = True
                for arm, sc in scores.items():
                    unit = units.get(arm, {}).get(s)
                    if unit is None:
                        row[arm] = {"ratio": None, "clears_floor": None,
                                    "why": "no floor unit for this stratum"}
                        continue
                    shift = float(abs(np.asarray(sc)[m].mean() - np.asarray(sc)[ref].mean()))
                    ratio = shift / unit
                    f = floors.get(arm, float("nan"))
                    row[arm] = {"signed_shift": float(np.asarray(sc)[m].mean()
                                                      - np.asarray(sc)[ref].mean()),
                                "ratio": ratio,
                                "clears_floor": bool(np.isfinite(f) and ratio > f)}
                rows.append(row)
    scorable = [r for r in rows if r.get("scorable")]
    per_arm = {}
    for arm in scores:
        vals = [r[arm]["clears_floor"] for r in scorable
                if isinstance(r.get(arm), dict) and r[arm]["clears_floor"] is not None]
        per_arm[arm] = {
            "n_conditions_scored": len(vals),
            "n_clearing": int(sum(vals)),
            "fraction_clearing": (float(np.mean(vals)) if vals else float("nan")),
        }
    any_arm = [any(isinstance(r.get(a), dict) and r[a]["clears_floor"] for a in scores)
               for r in scorable]
    return {
        "per_arm": per_arm,
        "fraction_clearing_on_any_arm": (float(np.mean(any_arm)) if any_arm
                                         else float("nan")),
        "n_conditions": len(rows),
        "n_conditions_scorable": len(scorable),
        "n_conditions_unscorable": len(rows) - len(scorable),
        "conditions": rows,
        "note": ("a condition is one (cell line, drug, plate); in Tahoe plate carries "
                 "the dose, so this is the (line, drug, dose) cell of the design. "
                 "Fractions are over SCORABLE conditions only."),
    }


# ---------------------------------------------------------------------------
# ER vs mitochondrial coupling, controlling for the generic HSP arm.
# ---------------------------------------------------------------------------


def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    def r(a, b):
        if a.std() < 1e-12 or b.std() < 1e-12:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])
    rxy, rxz, ryz = r(x, y), r(x, z), r(y, z)
    den = np.sqrt(max(1e-12, (1 - rxz ** 2) * (1 - ryz ** 2)))
    return float((rxy - rxz * ryz) / den)


def _split_half_reliability(batch: CellBatch, genes: list[str], strata: np.ndarray,
                            seed: int = 0) -> float:
    """Spearman-Brown split-half reliability of an arm score.

    This is needed, not optional. A partial correlation controlling for a NOISY measure
    only partly removes the shared component -- classic attenuation by measurement
    error. With a 12-gene HSP arm and a 22-gene mitochondrial arm, controlling for the
    HSP score leaves a large residual correlation even when the two arms are driven by
    nothing but a shared generic factor, and that residual reads as organelle coupling
    when it is an artefact of the control's reliability. Found by a test that built
    purely generic data and still got a partial r of 0.66.
    """
    present = [g for g in genes if g in set(batch.gene_names)]
    if len(present) < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(present))
    half = len(present) // 2
    a = [present[i] for i in perm[:half]]
    b = [present[i] for i in perm[half:2 * half]]
    union = set(present)
    za = _within_stratum_z(score_gene_set(batch, a, seed=seed, exclude_genes=union), strata)
    zb = _within_stratum_z(score_gene_set(batch, b, seed=seed, exclude_genes=union), strata)
    if za.std() < 1e-12 or zb.std() < 1e-12:
        return float("nan")
    r = float(np.corrcoef(za, zb)[0, 1])
    # Spearman-Brown: the full-length score is more reliable than either half.
    return float(max(0.0, min(1.0, 2 * r / (1 + r)))) if r > -1 else float("nan")


def _disattenuate(r: float, rel_x: float, rel_y: float) -> float:
    """r corrected for measurement error in both variables. Clipped to [-1, 1]."""
    if not (np.isfinite(r) and np.isfinite(rel_x) and np.isfinite(rel_y)) \
            or rel_x <= 0 or rel_y <= 0:
        return float("nan")
    return float(np.clip(r / np.sqrt(rel_x * rel_y), -1.0, 1.0))


def arm_coupling_report(batch: CellBatch, arms: dict | None = None,
                        er_arm: str = "er_upr", mito_arm: str = "mitochondrial",
                        control_arm: str = "hsp_control", seed: int = 0) -> dict:
    """ER-versus-mitochondrial correlation, per cell line and pooled, plus the partial
    correlation controlling for the generic HSP arm.

    Why the partial correlation is the number that matters. A proteasome inhibitor
    raises chaperone expression in every cell, and a cell that is globally more
    transcriptionally stressed will score higher on every arm at once. So a raw ER-mito
    correlation is partly just "this cell is stressed". Holding the HSP control arm
    fixed removes the shared generic component; what survives is coupling specific to
    the two organelles, which is the claim. If the partial correlation collapses toward
    zero while the raw one is high, the coupled framing is not supported and the honest
    statement is "both arms track generic stress".
    """
    arms = arms or arm_sets()
    scores = arm_scores(batch, arms, seed=seed)
    missing = [a for a in (er_arm, mito_arm, control_arm) if a not in scores]
    if missing:
        return {"available": False,
                "reason": f"arms {missing} have no genes present in this data",
                "arms_present": sorted(scores)}
    strata = _strata(batch)
    e = _within_stratum_z(scores[er_arm], strata)
    mt = _within_stratum_z(scores[mito_arm], strata)
    h = _within_stratum_z(scores[control_arm], strata)
    per_line = {}
    for line in np.unique(batch.cell_type):
        m = batch.cell_type == line
        if m.sum() < 30:
            continue
        per_line[str(line)] = {
            "n_cells": int(m.sum()),
            "r_er_mito": (float(np.corrcoef(e[m], mt[m])[0, 1])
                          if e[m].std() > 1e-12 and mt[m].std() > 1e-12 else float("nan")),
            "partial_r_er_mito_given_hsp": _partial_corr(e[m], mt[m], h[m]),
            "r_er_hsp": float(np.corrcoef(e[m], h[m])[0, 1]),
            "r_mito_hsp": float(np.corrcoef(mt[m], h[m])[0, 1]),
        }
    pooled_r = float(np.corrcoef(e, mt)[0, 1])
    pooled_pr = _partial_corr(e, mt, h)
    # Reliability-corrected partial correlation. The raw partial above UNDER-corrects,
    # because the HSP control arm is itself a noisy measure of the generic component:
    # on purely generic simulated data the raw partial still came out at 0.66 while the
    # raw correlation was 0.99. The corrected number is the one to read when deciding
    # whether the coupling is organelle-specific; the raw one is reported beside it
    # because the correction depends on the reliability estimates.
    rel = {a: _split_half_reliability(batch, arms[a], strata, seed=seed)
           for a in (er_arm, mito_arm, control_arm)}
    r_em = _disattenuate(pooled_r, rel[er_arm], rel[mito_arm])
    r_eh = _disattenuate(float(np.corrcoef(e, h)[0, 1]), rel[er_arm], rel[control_arm])
    r_mh = _disattenuate(float(np.corrcoef(mt, h)[0, 1]), rel[mito_arm], rel[control_arm])
    den = np.sqrt(max(1e-12, (1 - r_eh ** 2) * (1 - r_mh ** 2)))
    pooled_pr_corrected = float(np.clip((r_em - r_eh * r_mh) / den, -1.0, 1.0)) \
        if all(np.isfinite(x) for x in (r_em, r_eh, r_mh)) else float("nan")
    decisive = pooled_pr_corrected if np.isfinite(pooled_pr_corrected) else pooled_pr
    finite = [v["partial_r_er_mito_given_hsp"] for v in per_line.values()
              if np.isfinite(v["partial_r_er_mito_given_hsp"])]
    drop = pooled_r - pooled_pr
    return {
        "available": True,
        "pooled": {"r_er_mito": pooled_r, "partial_r_er_mito_given_hsp": pooled_pr,
                   "partial_r_corrected_for_arm_reliability": pooled_pr_corrected,
                   "disattenuated_r_er_mito": r_em,
                   "drop_from_controlling_hsp": drop},
        "arm_split_half_reliability": rel,
        "per_cell_line": per_line,
        "n_cell_lines": len(per_line),
        "partial_r_range_across_lines": ([float(min(finite)), float(max(finite))]
                                         if finite else None),
        "verdict": (
            "GENERIC: the ER-mito correlation is mostly the shared generic stress "
            "component -- controlling for the HSP arm removes most of it, so report "
            "'both arms track generic stress' rather than organelle coupling."
            if np.isfinite(decisive) and abs(decisive) < 0.5 * abs(pooled_r) else
            "SPECIFIC-ENOUGH: the ER-mito correlation survives controlling for the "
            "generic HSP arm, so the coupling is not merely shared stress amplitude."),
        "note": ("scores are robust-z within cell_type x plate before correlating, so "
                 "between-line offsets do not create the correlation. Arms are never "
                 "summed; this is a correlation between two separately scored arms. The "
                 "verdict uses the reliability-corrected partial correlation, because a "
                 "partial correlation on a noisy control arm under-corrects and the "
                 "leftover reads as organelle coupling."),
    }


# ---------------------------------------------------------------------------
# The printed gate summary table.
# ---------------------------------------------------------------------------


def gate_summary_table(batch: CellBatch, held_out_cell_types=(), twin_drugs=(),
                       control_drugs=("DMSO",), replication_samples=(),
                       escapers: dict | None = None, floor: dict | None = None,
                       floor_conditions: dict | None = None,
                       coupling: dict | None = None,
                       severity: dict | None = None,
                       max_lines_shown: int = 12) -> dict:
    """One table a human can read before deciding whether to spend GPU time.

    Four blocks, in the order a result has to be read in:
      1. cells and unique wells per drug and split, with the replication arm separated
         and labelled as a replication rather than a control;
      2. responder/escaper fractions per CELL LINE (never pooled per drug);
      3. the empirical DMSO floor and the fraction of conditions clearing it;
      4. ER-versus-mitochondrial correlation per lineage, raw and partial on the HSP arm.
    """
    held = {str(x) for x in held_out_cell_types}
    rep = {str(x) for x in replication_samples}
    well = np.asarray(batch.well).astype(str)
    is_rep = np.isin(well, sorted(rep)) if rep else np.zeros(len(batch), bool)
    is_held = np.isin(batch.cell_type.astype(str), sorted(held)) if held \
        else np.zeros(len(batch), bool)
    twins = {str(x) for x in twin_drugs}
    ctrls = {str(x) for x in control_drugs}

    rows = []
    for drug in sorted({str(x) for x in np.unique(batch.drug)}):
        dm = batch.drug.astype(str) == drug
        for arm_name, am in (("primary_plates", ~is_rep), ("replication_arm", is_rep)):
            for split_name, sm in (("seen_lines", ~is_held),
                                   ("heldout_lines", is_held)):
                m = dm & am & sm
                if not m.any():
                    continue
                rows.append({
                    "drug": drug,
                    "arm": arm_name,
                    "split": split_name,
                    "n_cells": int(m.sum()),
                    "n_unique_wells": int(len(np.unique(well[m]))),
                    "wells": sorted(np.unique(well[m]).tolist()),
                    "plates": sorted({str(x) for x in np.unique(batch.plate[m])}),
                    "n_cell_lines": int(len(np.unique(batch.cell_type[m]))),
                    "role": ("evaluated pair" if drug in twins else
                             "vehicle" if drug in ctrls else "probe-training drug"),
                })

    lines = []
    lines.append("GATE SUMMARY")
    lines.append("")
    lines.append("1. Cells and unique wells per drug and split")
    lines.append(f"   held-out cell lines: {sorted(held) if held else 'NONE SET'}")
    hdr = f"   {'drug':<22}{'arm':<17}{'split':<16}{'cells':>9}{'wells':>7}{'lines':>7}"
    lines.append(hdr)
    lines.append("   " + "-" * (len(hdr) - 3))
    for r in rows:
        lines.append(f"   {r['drug'][:21]:<22}{r['arm']:<17}{r['split']:<16}"
                     f"{r['n_cells']:>9,}{r['n_unique_wells']:>7}{r['n_cell_lines']:>7}")
    lines.append("   NOTE: the replication arm (ixazomib citrate, plates 10-12) changes "
                 "plate AND")
    lines.append("   formulation together, so it REPLICATES the dose axis on disjoint "
                 "wells; it does")
    lines.append("   not control for either one on its own.")
    lines.append("   NOTE: one well is one (drug, dose, plate) with ~50 cell lines "
                 "pooled inside it,")
    lines.append("   so cell line is nested in the well and the cell-line hold-out "
                 "costs no wells.")

    lines.append("")
    lines.append("2. Responder / escaper fraction per CELL LINE (not pooled per drug)")
    if escapers and escapers.get("per_cell_line"):
        lines.append(f"   {'cell line':<24}{'escapers':>10}{'responders':>12}{'scored':>9}")
        shown = sorted(escapers["per_cell_line"].items(),
                       key=lambda kv: -(kv[1]["escaper_fraction"]
                                        if np.isfinite(kv[1]["escaper_fraction"]) else -1)
                       )[:max_lines_shown]
        for line, v in shown:
            f = v["escaper_fraction"]
            lines.append(f"   {line[:23]:<24}{(f'{f:.1%}' if np.isfinite(f) else 'n/a'):>10}"
                         f"{v['n_responders']:>12,}{v['n_treated_scored']:>9,}")
        if len(escapers["per_cell_line"]) > max_lines_shown:
            lines.append(f"   ... {len(escapers['per_cell_line']) - max_lines_shown} "
                         "more lines in the JSON")
        lines.append(f"   overall: {escapers['overall_escaper_fraction']:.1%}  "
                     f"({escapers['verdict'].split(':')[0]})")
    else:
        lines.append("   not computed")

    lines.append("")
    lines.append("3. Empirical DMSO noise floor, from this dataset's own vehicle wells")
    if floor and not floor.get("floor_ratio_per_arm"):
        lines.append(f"   {floor.get('verdict', 'no floor')}")
    elif floor:
        for arm, f in floor.get("floor_ratio_per_arm", {}).items():
            cl = (floor_conditions or {}).get("per_arm", {}).get(arm, {})
            frac_ = cl.get("fraction_clearing")
            lines.append(f"   {arm:<18} floor x{f:.2f}   conditions clearing: "
                         + (f"{frac_:.1%} ({cl.get('n_clearing')}/"
                            f"{cl.get('n_conditions_scored')})"
                            if frac_ is not None and np.isfinite(frac_) else "n/a"))
        if floor_conditions:
            lines.append("   any arm: "
                         f"{floor_conditions['fraction_clearing_on_any_arm']:.1%} of "
                         f"{floor_conditions['n_conditions_scorable']} scorable "
                         f"conditions ({floor_conditions['n_conditions_unscorable']} "
                         "unscorable)")
        lines.append("   floor = 95th percentile of vehicle split-half shifts, in units "
                     "of their own")
        lines.append("   median. WITHIN-well, so optimistic. The 1.22 attributed to "
                     "bioRxiv")
        lines.append("   2026.10.02.754788v1 is NOT in that preprint and is not used.")
    else:
        lines.append("   not computed")

    lines.append("")
    lines.append("4. ER vs mitochondrial coupling, raw and controlling for the HSP arm")
    if coupling and coupling.get("available"):
        p = coupling["pooled"]
        lines.append(f"   pooled: r = {p['r_er_mito']:+.3f}, partial r | HSP = "
                     f"{p['partial_r_er_mito_given_hsp']:+.3f} "
                     f"(drop {p['drop_from_controlling_hsp']:+.3f})")
        lines.append(f"   {'cell line':<24}{'r(ER,mito)':>12}{'partial|HSP':>13}{'cells':>8}")
        for line, v in sorted(coupling["per_cell_line"].items(),
                              key=lambda kv: -abs(kv[1]["r_er_mito"]))[:max_lines_shown]:
            lines.append(f"   {line[:23]:<24}{v['r_er_mito']:>+12.3f}"
                         f"{v['partial_r_er_mito_given_hsp']:>+13.3f}{v['n_cells']:>8,}")
        lines.append(f"   {coupling['verdict'].split(':')[0]}")
    else:
        lines.append("   not computed"
                     + (f" -- {coupling.get('reason')}" if coupling else ""))

    if severity:
        lines.append("")
        lines.append("5. Severity baseline cosine against each arm (|cos|)")
        per = severity.get("per_arm", {})
        if not per:
            lines.append("   not computed: no arm has genes present in this data")
        for arm, v in per.items():
            lines.append(f"   {arm:<18}{v['abs_cosine']:>7.3f}   {v['reading']}")

    render = "\n".join(lines)
    return {
        "rows": rows,
        "held_out_cell_types": sorted(held),
        "replication_samples": sorted(rep),
        "render": render,
        "arms_never_summed": True,
    }
