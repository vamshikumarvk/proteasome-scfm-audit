"""Properties of the controls folded in on 2026-12-09, after the spec review.

Each test pins a way one of these controls could silently stop meaning what it says:

  * arms must be scored SEPARATELY. A summed composite cancels when one arm rises and
    another falls -- which is the HSPA5 situation, up under bortezomib and down under
    ixazomib in 7 of 9 matched conditions. So the test builds exactly that cancellation
    and checks the arms still report it.
  * the DMSO floor must come from the vehicle cells themselves, must be ~1 for a null
    condition by construction, and must refuse to exist rather than guess when there are
    no vehicle cells.
  * the zero-shared-well guard must RAISE, because a warning in a notebook scrolls past.
  * the ER-mito partial correlation must collapse when both arms are driven by a shared
    generic component, since that is the case the raw correlation cannot distinguish.
  * escaper fractions must be per cell line, not pooled per drug, because escape is
    cell-line specific and the pooled number hides a line sitting at ~100%.
"""
from __future__ import annotations

import numpy as np
import pytest

from toxprobe.data.escapers import escaper_report
from toxprobe.data.gene_sets import (ARM_ER_UPR, ARM_HSP_CONTROL, ARM_MITOCHONDRIAL,
                                     ARM_NRF2_OXIDATIVE, arm_report, arm_scores,
                                     arm_sets, load_gene_sets)
from toxprobe.data.interface import CellBatch
from toxprobe.data.label_feasibility import (arm_coupling_report, auto_holdout_cell_types,
                                             conditions_vs_floor, dmso_noise_floor,
                                             gate_summary_table, severity_cosines)
from toxprobe.experiments.common import assert_zero_shared_wells

ARMS = arm_sets()
ALL_ARM_GENES = [g for v in ARMS.values() for g in v]


def _batch(n_per=120, lines=("A549", "HT-29"), drugs=("DMSO", "bortezomib", "ixazomib"),
           effects=None, seed=0, n_filler=120, plate_of_drug=None):
    """A batch whose gene axis really contains the arm genes, so the arm scores are not
    silently empty. `effects[(drug, arm)]` shifts that arm's genes for that drug."""
    rng = np.random.default_rng(seed)
    genes = ALL_ARM_GENES + [f"FILLER{i}" for i in range(n_filler)]
    idx = {g: i for i, g in enumerate(genes)}
    effects = effects or {}
    X, drug, ct, plate, well = [], [], [], [], []
    for line in lines:
        for d in drugs:
            Z = rng.normal(5.0, 1.0, size=(n_per, len(genes)))
            for arm, arm_genes in ARMS.items():
                shift = effects.get((d, arm), 0.0)
                if shift:
                    cols = [idx[g] for g in arm_genes]
                    Z[:, cols] += shift
            X.append(Z)
            drug += [d] * n_per
            ct += [line] * n_per
            p = (plate_of_drug or {}).get(d, "plate1")
            plate += [p] * n_per
            well += [f"smp_{d}_{p}"] * n_per
    X = np.vstack(X).astype(np.float32)
    n = X.shape[0]
    return CellBatch(
        expr=X, gene_names=genes, cell_type=np.array(ct), drug=np.array(drug),
        dose=np.ones(n, np.float32), time_h=np.full(n, 24, np.float32),
        plate=np.array(plate), well=np.array(well),
        covariates={"gene_count": X.sum(1), "tscp_count": X.sum(1),
                    "pcnt_mito": rng.normal(5, 1, n)})


# ------------------------------------------------------------------ the arms


def test_arm_gene_lists_are_disjoint_and_exclude_hspa5():
    """Overlapping arms would make the ER-vs-mito correlation partly self-correlation,
    and HSPA5 is excluded on purpose: its sign is not the sign of ER stress."""
    sets = {k: set(v) for k, v in ARMS.items()}
    for a in sets:
        for b in sets:
            if a != b:
                assert not (sets[a] & sets[b]), (a, b, sets[a] & sets[b])
    assert "HSPA5" not in set(ALL_ARM_GENES)


def test_nrf2_arm_is_exactly_the_six_agreed_genes():
    assert ARM_NRF2_OXIDATIVE == ["SOD2", "HMOX1", "NQO1", "GCLM", "NFE2L2", "TXNRD1"]


def test_mito_arm_holds_no_mt_genes_so_it_is_not_the_mito_fraction():
    """`pcnt_mito` already measures the MT- genes and is part of the severity baseline;
    putting them in the arm too would make the arm and the baseline one variable."""
    assert not [g for g in ARM_MITOCHONDRIAL if g.startswith("MT-")]


def test_arms_are_scored_separately_so_opposite_shifts_do_not_cancel():
    """The HSPA5 situation, generalised: one arm up and one arm down in the same cells.
    A summed composite reports ~nothing; separate arms report both moves."""
    b = _batch(effects={("bortezomib", "er_upr"): +2.0,
                        ("bortezomib", "mitochondrial"): -2.0})
    sc = arm_scores(b, ARMS)
    veh = b.drug == "DMSO"
    btz = b.drug == "bortezomib"
    d_er = sc["er_upr"][btz].mean() - sc["er_upr"][veh].mean()
    d_mito = sc["mitochondrial"][btz].mean() - sc["mitochondrial"][veh].mean()
    assert d_er > 0.5 and d_mito < -0.5, (d_er, d_mito)
    # the composite everybody reaches for first: the two shifts nearly annihilate
    assert abs(d_er + d_mito) < 0.4 * abs(d_er)


def test_arm_report_states_the_provenance_and_refuses_a_composite():
    b = _batch()
    r = arm_report(b, ARMS)
    assert "composite_not_computed" in r and "never summed" in r["composite_not_computed"]
    # The ER list must not be attributed to a paper that contains no RNA-seq.
    assert "Sawant" in r["er_gene_list_provenance"] and "NOT from" in r["er_gene_list_provenance"]
    assert r["arms"]["hsp_control"]["role"].startswith("CONTROL")
    assert r["arms"]["er_upr"]["n_genes_present"] == len(ARM_ER_UPR)


def test_unknown_gene_set_source_still_raises_rather_than_falling_back():
    """The bug this guards against put placeholder gene lists into a real run while the
    output still called itself the consensus label."""
    class _GS:
        source, gmt_path, terms = "arms", None, {}

    class _Cfg:
        gene_sets = _GS()

    assert set(load_gene_sets(_Cfg())) == set(ARMS)
    _GS.source = "oxidative_only_typo"
    with pytest.raises(ValueError, match="unknown gene_sets.source"):
        load_gene_sets(_Cfg())


# ------------------------------------------------------- the empirical floor


def test_dmso_floor_is_derived_from_vehicle_cells_and_sits_just_above_one():
    """The floor is the 95th percentile of vehicle split-half shifts in units of their
    own median, so it must be above 1 (the median) and not wildly above it."""
    f = dmso_noise_floor(_batch(n_per=200), ARMS, control_drugs=("DMSO",), n_splits=100)
    assert f["scorable"]
    for arm, v in f["floor_ratio_per_arm"].items():
        assert 1.0 < v < 6.0, (arm, v)


def test_floor_refuses_to_exist_with_no_vehicle_arm_instead_of_guessing():
    b = _batch(drugs=("bortezomib", "ixazomib"))
    f = dmso_noise_floor(b, ARMS, control_drugs=("DMSO",), n_splits=20)
    assert not f["scorable"] and "NOT DERIVABLE" in f["verdict"]
    assert not f["floor_ratio_per_arm"] or all(
        not np.isfinite(v) for v in f["floor_ratio_per_arm"].values())


def test_floor_output_does_not_cite_the_unverified_1_22():
    """1.22 was attributed to bioRxiv 2026.10.02.754788v1; that preprint reports
    per-cell noise variance near 1.0 and contains no 1.22, so nothing may cite it."""
    f = dmso_noise_floor(_batch(n_per=80), ARMS, n_splits=20)
    blob = " ".join(str(v) for v in f.values())
    assert "1.22" in f["unverified_literature_value"]
    assert "NOT supported by its claimed source" in f["unverified_literature_value"]
    # and the floor itself is ours, not that number
    assert all(abs(v - 1.22) > 1e-6 for v in f["floor_ratio_per_arm"].values())
    assert "within-well" in f["within_well_caveat"].lower()


def test_a_real_shift_clears_the_floor_and_a_null_condition_does_not():
    b = _batch(n_per=200, effects={("bortezomib", "er_upr"): +1.5})
    f = dmso_noise_floor(b, ARMS, control_drugs=("DMSO",), n_splits=100)
    c = conditions_vs_floor(b, f, ARMS, control_drugs=("DMSO",))
    rows = {(r["cell_line"], r["drug"]): r for r in c["conditions"]}
    for line in ("A549", "HT-29"):
        assert rows[(line, "bortezomib")]["er_upr"]["clears_floor"] is True
        # ixazomib was given no effect at all: it must not clear on any arm
        assert not any(rows[(line, "ixazomib")][a]["clears_floor"] for a in ARMS)
    assert 0.0 < c["fraction_clearing_on_any_arm"] < 1.0


def test_conditions_with_no_vehicle_on_their_plate_are_unscorable_not_unmoved():
    b = _batch(n_per=60, plate_of_drug={"DMSO": "plate1", "bortezomib": "plate1",
                                        "ixazomib": "plate9"})
    f = dmso_noise_floor(b, ARMS, control_drugs=("DMSO",), n_splits=40)
    c = conditions_vs_floor(b, f, ARMS, control_drugs=("DMSO",))
    ixa = [r for r in c["conditions"] if r["drug"] == "ixazomib"]
    assert ixa and all(r["scorable"] is False for r in ixa)
    assert all("no vehicle arm" in r["why"] for r in ixa)
    assert c["n_conditions_unscorable"] == len(ixa)


# --------------------------------------------------- zero-shared-well guard


def test_zero_shared_well_check_raises_on_a_shared_well():
    with pytest.raises(ValueError, match="both sides"):
        assert_zero_shared_wells(["w1", "w2"], ["w2", "w3"], "primary vs replication")


def test_zero_shared_well_check_passes_on_disjoint_wells_and_reports_counts():
    r = assert_zero_shared_wells(["w1", "w1", "w2"], ["w9"], "cross-plate")
    assert r["zero_shared_wells"] and r["n_wells_train"] == 2 and r["n_wells_eval"] == 1


def test_cell_line_holdout_is_not_a_well_split_which_is_why_the_guard_is_separate():
    """Cell line is nested inside the well in Tahoe, so a cell-line hold-out shares
    wells with training by construction. The guard therefore belongs on the cross-plate
    arm, not on the primary split -- this test pins that reading of the layout."""
    b = _batch()
    held = auto_holdout_cell_types(sorted(set(b.cell_type.tolist())), 0.5)
    cross = np.isin(b.cell_type, held)
    assert set(np.unique(b.well[cross])) == set(np.unique(b.well[~cross]))


# ------------------------------------------------- ER vs mito, partialling HSP


def test_partial_correlation_collapses_when_both_arms_track_a_generic_component():
    """Per-cell generic stress raises ER, mito and HSP together. The raw ER-mito
    correlation is then high and says nothing; the partial correlation must not."""
    rng = np.random.default_rng(0)
    b = _batch(n_per=300)
    generic = rng.normal(0, 2.0, size=len(b))
    idx = {g: i for i, g in enumerate(b.gene_names)}
    for arm in ("er_upr", "mitochondrial", "hsp_control"):
        cols = [idx[g] for g in ARMS[arm]]
        b.expr[:, cols] += generic[:, None].astype(np.float32)
    r = arm_coupling_report(b, ARMS)
    assert r["available"]
    assert r["pooled"]["r_er_mito"] > 0.5
    # The RAW partial correlation under-corrects badly here -- it comes out near 0.66
    # against a raw correlation of 0.99, because the HSP control arm is itself a noisy
    # measure of the generic factor (12 genes against 18 and 22). That residual would
    # read as organelle coupling. The reliability-corrected partial is the number the
    # verdict uses, and it is the one that has to collapse.
    assert r["pooled"]["partial_r_er_mito_given_hsp"] > 0.4
    assert abs(r["pooled"]["partial_r_corrected_for_arm_reliability"]) < 0.3
    assert all(0.5 < v <= 1.0 for v in r["arm_split_half_reliability"].values())
    assert r["verdict"].startswith("GENERIC")


def test_partial_correlation_survives_coupling_that_is_not_generic():
    """ER and mito driven by a shared factor that does NOT touch the HSP arm: the
    partial correlation must survive, or the control would hide real coupling."""
    rng = np.random.default_rng(1)
    b = _batch(n_per=300)
    coupled = rng.normal(0, 2.0, size=len(b))
    idx = {g: i for i, g in enumerate(b.gene_names)}
    for arm in ("er_upr", "mitochondrial"):
        cols = [idx[g] for g in ARMS[arm]]
        b.expr[:, cols] += coupled[:, None].astype(np.float32)
    r = arm_coupling_report(b, ARMS)
    assert r["pooled"]["partial_r_er_mito_given_hsp"] > 0.5
    assert r["verdict"].startswith("SPECIFIC-ENOUGH")
    assert r["n_cell_lines"] == 2


def test_arm_coupling_reports_unavailable_rather_than_nan_when_arms_are_absent():
    b = _batch(n_filler=20)
    b.gene_names = [f"X{i}" for i in range(len(b.gene_names))]
    r = arm_coupling_report(b, ARMS)
    assert r["available"] is False and "no genes present" in r["reason"]


def test_severity_cosine_is_reported_per_arm_and_absolute():
    b = _batch(n_per=100)
    r = severity_cosines(b, ARMS)
    assert set(r["per_arm"]) == set(ARMS)
    for v in r["per_arm"].values():
        assert 0.0 <= v["abs_cosine"] <= 1.0 + 1e-6
        assert abs(v["abs_cosine"] - abs(v["cosine"])) < 1e-9


# ------------------------------------------------------------- escaper split


def test_escaper_fractions_are_reported_per_cell_line_and_not_only_pooled_per_drug():
    """One line responding and the other not must be visible: the pooled per-drug
    number averages them into something that describes neither."""
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(60)]
    X, drug, ct, plate = [], [], [], []
    for line, frac in (("RESPONDER", 1.0), ("ESCAPER", 0.0)):
        for d in ("DMSO", "bortezomib"):
            Z = rng.normal(0, 1, size=(200, len(genes)))
            if d != "DMSO":
                k = int(200 * frac)
                Z[:k, :10] += 8.0
            X.append(Z); drug += [d] * 200; ct += [line] * 200; plate += ["plate1"] * 200
    X = np.vstack(X).astype(np.float32)
    b = CellBatch(expr=X, gene_names=genes, cell_type=np.array(ct),
                  drug=np.array(drug), dose=np.ones(len(X), np.float32),
                  time_h=np.full(len(X), 24, np.float32), plate=np.array(plate))
    r = escaper_report(b, control_drugs=("DMSO",))
    assert r["per_cell_line"]["RESPONDER"]["escaper_fraction"] < 0.15
    assert r["per_cell_line"]["ESCAPER"]["escaper_fraction"] > 0.85
    # the per-line-per-drug cross-tab exists, and the pooled per-drug number sits
    # between the two lines -- i.e. describes neither
    pooled = r["per_drug"]["bortezomib"]["escaper_fraction"]
    assert 0.3 < pooled < 0.7
    assert r["per_cell_line_and_drug"]["ESCAPER|bortezomib"]["escaper_fraction"] > 0.85


# ------------------------------------------------------------ the gate table


def test_gate_summary_table_separates_the_replication_arm_and_counts_wells():
    b = _batch(n_per=50, drugs=("DMSO", "bortezomib", "ixazomib", "ixazomib-citrate"),
               plate_of_drug={"ixazomib-citrate": "plate10"})
    f = dmso_noise_floor(b, ARMS, control_drugs=("DMSO",), n_splits=40)
    t = gate_summary_table(
        b, held_out_cell_types=["HT-29"], twin_drugs=["bortezomib", "ixazomib"],
        control_drugs=["DMSO"], replication_samples=["smp_ixazomib-citrate_plate10"],
        escapers=escaper_report(b, control_drugs=("DMSO",)), floor=f,
        floor_conditions=conditions_vs_floor(b, f, ARMS, control_drugs=("DMSO",)),
        coupling=arm_coupling_report(b, ARMS), severity=severity_cosines(b, ARMS))
    rep = [r for r in t["rows"] if r["arm"] == "replication_arm"]
    assert rep and all(r["drug"] == "ixazomib-citrate" for r in rep)
    assert {r["split"] for r in rep} == {"seen_lines", "heldout_lines"}
    # every row carries both counts the table promises
    assert all(r["n_cells"] > 0 and r["n_unique_wells"] >= 1 for r in t["rows"])
    # and the render says what the replication arm can and cannot do
    assert "REPLICATES" in t["render"] and "not control for either one" in t["render"]
    assert "per CELL LINE" in t["render"]
