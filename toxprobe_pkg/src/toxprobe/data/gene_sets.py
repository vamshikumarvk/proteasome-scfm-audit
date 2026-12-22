"""Gene-set scores and the coupled-stress label.

The label is the experiment's dependent variable, so it is deliberately boring and
explicit: a control-gene-matched set score per axis (the scanpy `score_genes` recipe),
then a two-sided quantile rule computed WITHIN cell type and plate.

Two-sided on purpose: a one-sided label puts mildly stressed cells in the negative
class and inflates AUROC. Cells in the middle band are dropped, not labelled 0.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .interface import CellBatch

# ---------------------------------------------------------------------------
# PRIMARY label: the data-driven cross-proteasome-inhibitor consensus signatures.
# These are preferred over GO because they were derived empirically from public
# bortezomib, MG-132 and MLN-2238 (ixazomib) signatures, so ixazomib is part of the label's
# derivation (the source paper does not claim invariance across drug, time, concentration
# or cell line), and because they are not curated from the same annotation databases whose statistics
# the model absorbed during pretraining (the circularity critique).
# Source: PMC11322189, via the project's literature review.
# Signed: a module score must add the UP genes and subtract the DOWN genes, or the two
# halves cancel.
CONSENSUS_CROSS_PI = {
    "up": ["BAG3", "CXCL2", "DDIT4", "DNAJB1", "GADD45A", "HMOX1", "KCTD5", "MYC"],
    "down": ["IGFBP3", "HMGA2", "HOXA10", "RRS1"],
}
CONSENSUS_BORTEZOMIB = {
    "up": ["ATF3", "BAG3", "DDIT3", "DNAJB1", "DNAJB4", "GABARAPL1", "GADD45A", "HMOX1",
           "HSPA6", "HSPH1", "PPP1R15A"],
    "down": [],
}
# The proteasome bounce-back (NFE2L1/NRF1 driven) is a coherent, low-amplitude,
# near-rank-1 direction: easy for a regularized probe, invisible to per-gene DE cutoffs.
# Kept as its own axis rather than folded into the others.
PROTEASOME_BOUNCEBACK_PREFIXES = ("PSMA", "PSMB", "PSMC", "PSMD")
PROTEASOME_BOUNCEBACK_EXTRA = ["POMP", "NFE2L1"]

# SECONDARY / sanity-check GO sets, with the traps named.
#   GO:0034976 (MSigDB M10844, 272 genes) -- highest-recall ER label, superset of
#     GO:0030968, so those two are NOT independent labels.
#   GO:0034599 -- cell-autonomous oxidative response; better for in vitro work than
#     GO:0006979, which is kept only to rescue HMOX1.
#   GO:0070059 -- terminal-UPR arm; the set most likely to separate lethal from
#     adaptive doses.
# DO NOT USE as a label:
#   HALLMARK_UNFOLDED_PROTEIN_RESPONSE (M5922): not purely ER, carries ISR and a
#     translation/ribosome-biogenesis block that covaries with cell size, cycle and
#     sequencing depth -- the single biggest trap for a probe label in scRNA-seq.
#   HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY (M5938): contains HMOX2, not HMOX1, so it
#     under-detects the proteasome-inhibitor oxidative response.
GO_SECONDARY = {
    "er_stress": "GO:0034976",
    "oxidative_stress_cellular": "GO:0034599",
    "terminal_upr": "GO:0070059",
    "unfolded_protein": "GO:0034620",
}

# HSPA5/BiP is deliberately NOT a headline gene. BiP induction under proteasome
# inhibition is inconsistent and sometimes absent, BiP is in neither consensus
# signature, and it is non-discriminating in direct endothelial comparison. Its sign is
# not the sign of ER stress, so an observed sign flip between two drugs is most likely
# occupancy kinetics, translational attenuation or compositional normalization.
DEMOTED_GENES = {"HSPA5"}

# ---------------------------------------------------------------------------
# THE FOUR ARMS, SCORED SEPARATELY AND NEVER SUMMED.
# ---------------------------------------------------------------------------
# Why there is no composite. HSPA5 moves UP under bortezomib and DOWN under ixazomib in
# 7 of 9 matched (line, dose) conditions, so at least one canonical ER gene has opposite
# signs in the two drugs being contrasted. A summed score over arms (or over genes
# within an arm) lets one arm's rise cancel another's fall and reports the cancellation
# as "no stress". So `arm_scores` returns one score per arm, `arm_report` carries them
# side by side, and nothing in this module adds them together. If a single number is
# ever wanted, state which arm it is.
#
# PROVENANCE, because it has been mis-stated: the ER/UPR list below is the standard
# PERK/ATF6/IRE1 marker set from the UPR literature. It is NOT taken from the
# Sawant/Mandal Frontiers in Immunology paper -- that study produced no RNA-seq at all,
# so it cannot supply a gene list, and citing it for one would be a fabricated citation.
# HSPA5/BiP is excluded for the reason in DEMOTED_GENES above.
ARM_ER_UPR = ["DDIT3", "ATF3", "ATF4", "XBP1", "ATF6", "ERN1", "EIF2AK3", "HERPUD1",
              "DNAJB9", "EDEM1", "SEL1L", "PDIA4", "PDIA6", "HYOU1", "TRIB3", "CHAC1",
              "PPP1R15A", "SDF2L1"]
# The NRF2 / oxidative arm, exactly the six genes the change list named. Kept at six
# rather than padded with SLC7A11/SRXN1/GCLC: the set is the one that was agreed, and
# quietly widening a label set between the spec and the run is how two numbers that
# look comparable stop being comparable.
ARM_NRF2_OXIDATIVE = ["SOD2", "HMOX1", "NQO1", "GCLM", "NFE2L2", "TXNRD1"]
# Mitochondrial arm: nuclear-encoded OXPHOS subunits across all five complexes
# (MitoCarta pathway membership). Deliberately not the mitochondrially-encoded MT- genes
# -- those are what `pcnt_mito` already measures, and reusing them here would make the
# arm and the severity baseline the same variable wearing two names. The mito FRACTION
# is reported beside this arm, never inside it, for the same reason.
ARM_MITOCHONDRIAL = ["NDUFA4", "NDUFB8", "NDUFS1", "NDUFS3", "SDHA", "SDHB",
                     "UQCRC1", "UQCRC2", "CYC1", "COX4I1", "COX5A", "COX5B",
                     "COX6B1", "COX7A2", "COX7C", "ATP5F1A", "ATP5F1B", "ATP5MC1",
                     "ATP5PB", "TOMM20", "TIMM23", "VDAC1"]
# Generic heat-shock arm, the CONTROL. A proteasome inhibitor raises this in every cell
# type, so if the ER and mitochondrial arms track it one-for-one there is no
# organelle-specific story left to tell -- which is what the partial correlation in
# `label_feasibility.arm_coupling_report` tests.
ARM_HSP_CONTROL = ["HSPA1A", "HSPA1B", "HSPA6", "HSPH1", "DNAJB1", "DNAJA1", "HSPB1",
                   "HSP90AA1", "BAG3", "CHORDC1", "HSPE1", "DNAJB4"]

HSPA5_NOTE = (
    "HSPA5/BiP is in no arm. It goes up under bortezomib and down under ixazomib in 7 "
    "of 9 matched conditions, so including it in a summed ER score makes the score "
    "partly cancel; its sign is not the sign of ER stress. Report it as a single gene "
    "if at all.")


def arm_sets() -> dict[str, list[str]]:
    """The four arms, as separate sets. Scored separately, never summed."""
    return {
        "er_upr": list(ARM_ER_UPR),
        "nrf2_oxidative": list(ARM_NRF2_OXIDATIVE),
        "mitochondrial": list(ARM_MITOCHONDRIAL),
        "hsp_control": list(ARM_HSP_CONTROL),
    }


# Small GO fragments, for the synthetic path and smoke tests only. Never for a result.
BUILTIN_PLACEHOLDER: dict[str, list[str]] = {
    "er_stress": ["DDIT3", "XBP1", "ATF4", "ATF6", "ERN1", "EIF2AK3", "HERPUD1",
                  "PDIA4", "PDIA6", "SEL1L", "DNAJB9", "EDEM1", "HYOU1"],
    "oxidative_stress": ["SOD1", "SOD2", "CAT", "GPX1", "TXN", "TXNRD1", "PRDX1", "NQO1",
                         "HMOX1", "GCLM", "SLC7A11", "SRXN1", "TXNIP"],
    "proteotoxic_stress": ["HSPA1A", "HSPA1B", "HSPB1", "DNAJB1", "HSPH1", "BAG3", "UBB",
                           "UBC", "SQSTM1", "HSP90AA1", "DNAJA1", "CHORDC1"],
}


def jaccard_overlap(sets: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    """Pairwise Jaccard between label sets. Report it: two sets with high overlap are
    one label wearing two names, and GO:0030968 is a strict subset of GO:0034976."""
    out: dict[str, dict[str, float]] = {}
    for a, ga in sets.items():
        sa = set(ga)
        out[a] = {}
        for b_, gb in sets.items():
            sb = set(gb)
            out[a][b_] = len(sa & sb) / len(sa | sb) if (sa | sb) else float("nan")
    return out


def load_gene_sets(cfg, dataset=None) -> dict[str, list[str]]:
    """Resolve the three axis gene sets. Order of preference:
    1. a GMT file (what you should use for real runs: export the GO terms to GMT),
    2. sets published by the dataset itself (the synthetic adapter does this),
    3. the placeholder above.
    """
    gs = cfg.gene_sets
    if gs.source == "gmt":
        if not gs.gmt_path:
            raise ValueError("gene_sets.gmt_path is required when source == 'gmt'")
        return read_gmt(gs.gmt_path, wanted=set(gs.terms.values()) | set(gs.terms))
    if gs.source == "consensus":
        # The PRIMARY label for every real run. This branch used to be missing, so
        # a Tahoe config (e.g. configs/tahoe100m.yaml) that sets source: consensus silently fell
        # through to BUILTIN_PLACEHOLDER below and would have run the whole
        # Tahoe analysis on placeholder gene sets while reporting it as the consensus label.
        return consensus_axis_sets()
    if gs.source == "arms":
        # The four separately-scored arms as the label axes. Note that `hsp_control` is
        # a CONTROL arm, so using this source as the coupled label would require every
        # arm including the control to be elevated -- which is not what the control is
        # for. It exists so an arm-based label can be requested explicitly rather than
        # arrived at by accident; the arm REPORT does not need it.
        return arm_sets()
    if gs.source == "builtin_placeholder":
        if dataset is not None and hasattr(dataset, "label_gene_sets"):
            return dataset.label_gene_sets()
        return {k: list(v) for k, v in BUILTIN_PLACEHOLDER.items()}
    raise ValueError(
        f"unknown gene_sets.source {gs.source!r}; expected one of "
        "'consensus', 'arms', 'gmt', 'builtin_placeholder'. Refusing to guess, because the "
        "silent fallback here would substitute placeholder gene sets into a real run.")


def consensus_axis_sets() -> dict[str, list[str]]:
    """The three label axes, built from the data-derived consensus signatures.

    The coupled label needs axes that can be elevated INDEPENDENTLY, or "high on all
    three" is one claim wearing three hats. So the cross-inhibitor consensus is split by
    the biology it reports rather than used whole:

      * proteotoxic  -- chaperone / heat-shock arm (HSF1)
      * isr          -- integrated stress response arm (eIF2a-ATF4-CHOP)
      * oxidative    -- NRF2 / redox arm

    Membership is drawn only from CONSENSUS_CROSS_PI and CONSENSUS_BORTEZOMIB, so the
    label is not curated from the annotation databases whose statistics the model
    absorbed in pretraining. The sets are small -- 3 to 5 genes an axis -- which is a
    real limitation and the reason `direction_report.concordance` has to run first:
    under roughly five genes an axis the score is noisy, and a single sign-discordant
    gene can dominate it.
    """
    return {
        "proteotoxic": ["BAG3", "DNAJB1", "DNAJB4", "HSPA6", "HSPH1"],
        "isr": ["DDIT3", "DDIT4", "ATF3", "GADD45A", "PPP1R15A"],
        "oxidative": ["HMOX1", "CXCL2", "GABARAPL1"],
    }


def read_gmt(path: str, wanted: set[str] | None = None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name, _desc, *genes = parts
            if wanted is None or name in wanted:
                out[name] = [g for g in genes if g]
    if wanted and not out:
        raise KeyError(f"none of {sorted(wanted)} found in {path}")
    return out


def score_gene_set(batch: CellBatch, genes: list[str], n_bins: int = 25,
                   n_ctrl_per_bin: int = 50, seed: int = 0,
                   exclude_genes: set[str] | None = None) -> np.ndarray:
    """Control-gene-matched score: mean(set) - mean(expression-matched control genes).
    Subtracting the matched control is what stops the score from being a proxy for
    library size or for how highly expressed the set happens to be.

    `exclude_genes` must contain the union of ALL axis gene sets, not just this one.
    Without that, a coupled-stress cell has its other raised axes sitting in the control
    pool, the subtraction cancels the signal, and the coupled label silently stops
    firing -- which is exactly what happened the first time this was run.
    """
    name_to_idx = {g: i for i, g in enumerate(batch.gene_names)}
    idx = np.array([name_to_idx[g] for g in genes if g in name_to_idx], dtype=int)
    banned = np.array([name_to_idx[g] for g in (exclude_genes or set()) if g in name_to_idx], dtype=int)
    if idx.size == 0:
        raise KeyError("no gene of this set is present in the data; check gene naming "
                       "(HGNC symbol vs Ensembl id) and, for L1000, landmark coverage")
    means = batch.expr.mean(axis=0)
    order = np.argsort(means)
    bin_of = np.empty_like(order)
    bin_of[order] = np.arange(means.size) // max(1, means.size // n_bins)
    rng = np.random.default_rng(seed)
    ctrl: list[int] = []
    for b in np.unique(bin_of[idx]):
        pool = np.setdiff1d(np.flatnonzero(bin_of == b), np.union1d(idx, banned))
        if pool.size:
            ctrl.extend(rng.choice(pool, size=min(n_ctrl_per_bin, pool.size), replace=False))
    ctrl_arr = np.array(ctrl, dtype=int)
    score = batch.expr[:, idx].mean(axis=1)
    if ctrl_arr.size:
        score = score - batch.expr[:, ctrl_arr].mean(axis=1)
    return score.astype(np.float32)


@dataclass
class CoupledStressLabels:
    y: np.ndarray            # 1 coupled, 0 clean, -1 dropped (ambiguous middle band)
    scores: dict[str, np.ndarray]
    label_genes: list[str]   # union of the sets, for the masking control

    @property
    def keep(self) -> np.ndarray:
        return self.y >= 0


def coupled_stress_labels(batch: CellBatch, gene_sets: dict[str, list[str]],
                          z_high: float = 1.5, z_low: float = 0.5,
                          control_drugs: tuple[str, ...] = ("DMSO", "untreated", "vehicle"),
                          seed: int = 0) -> CoupledStressLabels:
    """Label 1 when EVERY axis is elevated above vehicle, 0 when NO axis is, -1 otherwise.

    Each axis score is turned into a robust z against the VEHICLE CONTROL cells of the
    same stratum (cell_type x plate):

        z = (score - median(vehicle)) / (1.4826 * MAD(vehicle))

    A cell is positive when every axis has z >= `z_high`, negative when every axis has
    z < `z_low`, and dropped in between -- which is what makes the label about COUPLING
    rather than about stress in general. A cell raised on one axis only (a single-axis
    stressor, or a proteasome inhibitor that spares the other organelles) is dropped,
    not called negative.

    Why robust z rather than a vehicle quantile: with a few dozen vehicle cells per
    plate, a 90th-percentile threshold moves with sampling noise, and the positive rate
    swung by a factor of two between runs that differed only in which drugs were in the
    screen. Median/MAD is stable at that sample size. Thresholds relative to vehicle
    (not to the whole stratum) matter too: in a screen full of single-axis stressors, a
    whole-stratum quantile per axis is set by whichever compound maximizes that one
    axis, and "high on all three" becomes nearly unreachable.
    """
    union = sorted({g for gs in gene_sets.values() for g in gs})
    scores = {k: score_gene_set(batch, g, seed=seed, exclude_genes=set(union))
              for k, g in gene_sets.items()}
    y = np.full(len(batch), -1, dtype=np.int8)
    strata = np.char.add(np.char.add(batch.cell_type.astype(str), "|"), batch.plate.astype(str))
    is_ctrl = np.isin(batch.drug, list(control_drugs))
    for s in np.unique(strata):
        m = np.flatnonzero(strata == s)
        ref = m[is_ctrl[m]]
        if ref.size < 20:
            warnings.warn(
                f"stratum {s!r} has only {ref.size} vehicle cells; the z thresholds will "
                "be noisy below ~20", RuntimeWarning)
        if ref.size < 3:  # no usable vehicle arm: fall back to the stratum itself
            ref = m
        hi = np.ones(m.size, dtype=bool)
        lo = np.ones(m.size, dtype=bool)
        for v in scores.values():
            med = np.median(v[ref])
            mad = 1.4826 * np.median(np.abs(v[ref] - med))
            z = (v[m] - med) / (mad if mad > 1e-9 else (v[ref].std() + 1e-9))
            hi &= z >= z_high
            lo &= z < z_low
        y[m[hi]] = 1
        y[m[lo & ~hi]] = 0
    return CoupledStressLabels(y=y, scores=scores, label_genes=union)


def signed_module_score(batch: CellBatch, up: list[str], down: list[str],
                        seed: int = 0, exclude_genes: set[str] | None = None) -> np.ndarray:
    """Module score for a SIGNED signature: mean(up) - mean(down), each control-matched.

    A signed consensus signature scored as one unsigned set cancels itself out, which is
    the quiet way to get a label that measures nothing.
    """
    ex = set(exclude_genes or set()) | set(up) | set(down)
    s_up = score_gene_set(batch, up, seed=seed, exclude_genes=ex) if up else 0.0
    s_dn = score_gene_set(batch, down, seed=seed, exclude_genes=ex) if down else 0.0
    return np.asarray(s_up - s_dn, dtype=np.float32)


def arm_scores(batch: CellBatch, arms: dict[str, list[str]] | None = None,
               seed: int = 0) -> dict[str, np.ndarray]:
    """One control-gene-matched score per arm. Nothing is summed across arms.

    The control pool excludes the union of ALL arm genes, so a cell that is elevated on
    two arms does not have one of them subtracted away as "control" from the other --
    the bug that once stopped the coupled label from firing at all.

    The mitochondrial arm is returned here as a gene-set score only. The mitochondrial
    FRACTION is a separate quantity (and part of the severity baseline), so it is
    reported beside the arm by `arm_report` and never folded into it.
    """
    arms = arms or arm_sets()
    union = {g for gs in arms.values() for g in gs}
    out: dict[str, np.ndarray] = {}
    for name, genes in arms.items():
        present = [g for g in genes if g in set(batch.gene_names)]
        if not present:
            continue
        out[name] = score_gene_set(batch, present, seed=seed, exclude_genes=union)
    return out


def arm_report(batch: CellBatch, arms: dict[str, list[str]] | None = None,
               seed: int = 0) -> dict:
    """Per-arm coverage and summary statistics, side by side and never aggregated."""
    arms = arms or arm_sets()
    present_names = set(batch.gene_names)
    scores = arm_scores(batch, arms, seed=seed)
    mito_frac = batch.covariates.get("pcnt_mito")
    return {
        "arms": {
            name: {
                "n_genes_requested": len(genes),
                "genes_present": [g for g in genes if g in present_names],
                "n_genes_present": sum(1 for g in genes if g in present_names),
                "mean": float(np.mean(scores[name])) if name in scores else None,
                "sd": float(np.std(scores[name])) if name in scores else None,
                "role": ("CONTROL: a proteasome inhibitor raises this in every cell "
                         "type, so it bounds how organelle-specific the other arms are"
                         if name == "hsp_control" else "stress arm"),
            }
            for name, genes in arms.items()
        },
        "mito_fraction_reported_separately": (
            {"mean": float(np.mean(mito_frac)), "sd": float(np.std(mito_frac))}
            if mito_frac is not None else
            {"available": False,
             "reason": "no pcnt_mito covariate in this batch"}),
        "composite_not_computed": (
            "deliberate: arms are never summed. HSPA5 flips sign between the two drugs "
            "in 7 of 9 matched conditions, so a composite partly cancels. " + HSPA5_NOTE),
        "er_gene_list_provenance": (
            "standard PERK/ATF6/IRE1 UPR markers from the UPR literature. NOT from the "
            "Sawant/Mandal Frontiers in Immunology paper, which contains no RNA-seq and "
            "therefore cannot supply a gene list."),
        "thin_arms": [n for n, g in arms.items()
                      if sum(1 for x in g if x in present_names) < 3],
    }


def mask_label_genes(batch: CellBatch, label_genes: list[str]) -> CellBatch:
    """H1 circularity control: zero the label genes in the model input. If probe AUROC
    survives this, the model is inferring the stress state from other genes."""
    keep = {g for g in label_genes}
    out = batch.select(np.arange(len(batch)))
    cols = [i for i, g in enumerate(out.gene_names) if g in keep]
    out.expr = out.expr.copy()
    out.expr[:, cols] = 0.0
    out.meta = dict(out.meta, masked_label_genes=len(cols))
    return out


def mask_random_genes(batch: CellBatch, n: int, seed: int = 0,
                      avoid: set[str] | None = None) -> CellBatch:
    """Length-matched random deletion, the companion to `mask_label_genes`.

    Masking the label genes removes information AND shortens the input. Without a
    length-matched random deletion you cannot tell which of the two caused the drop, and
    the label-ablation control is the one a reviewer asks for first.
    """
    rng = np.random.default_rng(seed)
    pool = [i for i, g in enumerate(batch.gene_names) if g not in (avoid or set())]
    cols = rng.choice(pool, size=min(n, len(pool)), replace=False)
    out = batch.select(np.arange(len(batch)))
    out.expr = out.expr.copy()
    out.expr[:, cols] = 0.0
    out.meta = dict(out.meta, masked_random_genes=int(len(cols)))
    return out


def matched_control_genes(batch: CellBatch, stress_idx: list[int], seed: int = 0,
                          n_per_gene: int = 3, avoid: set[str] | None = None) -> list[int]:
    """Control genes matched to `stress_idx` on MEAN EXPRESSION, for the native-head
    readout's control subtraction.

    Why matched and not random. The masked-gene head is asked to fill a slot that a
    highly-expressed gene occupied, and it answers largely from the corpus abundance
    prior: abundant genes win. The stress genes are abundant. So an unmatched control set
    makes the score mostly a statement about abundance, in the stress genes' favour, and
    the readout would look informative on every cell including vehicle ones.

    Matching on the data's own mean expression removes that. The residual is what the
    head says about THIS cell rather than about the gene's typical abundance.
    """
    rng = np.random.default_rng(seed)
    mean = batch.expr.mean(axis=0)
    stress = set(int(i) for i in stress_idx)
    blocked = {i for i, g in enumerate(batch.gene_names) if g in (avoid or set())}
    pool = np.array([i for i in range(len(batch.gene_names))
                     if i not in stress and i not in blocked])
    if pool.size == 0:
        raise ValueError("no genes left to draw expression-matched controls from")
    chosen: list[int] = []
    taken: set[int] = set()
    for i in stress:
        # Nearest unused genes by mean expression, then one at random among them, so the
        # control set is matched without being deterministic across seeds.
        order = pool[np.argsort(np.abs(mean[pool] - mean[i]))]
        cands = [int(j) for j in order if int(j) not in taken][:max(n_per_gene * 3, 5)]
        if not cands:
            break
        pick = [int(x) for x in rng.choice(cands, size=min(n_per_gene, len(cands)),
                                          replace=False)]
        taken.update(pick)
        chosen.extend(pick)
    if not chosen:
        raise ValueError("expression-matched control set came out empty")
    return sorted(set(chosen))
