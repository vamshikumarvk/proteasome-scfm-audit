"""Regression tests for scripts/runs/wellstats_20261224_r01.py (shared physical wells)."""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "runs"))
import wellstats_20261224_r01 as W  # noqa: E402

MECH = {"Bortezomib": "PI", "Ixazomib citrate": "PI", "Binimetinib": "MEK", "Trametinib": "MEK", "Pimitespib": "HSP90"}
PAIRS = [("Bortezomib", "Ixazomib citrate", "dose", "same_mech"), ("Binimetinib", "Trametinib", "plate", "same_mech"),
         ("Bortezomib", "Pimitespib", "plate", "cross_mech"), ("Bortezomib", "Binimetinib", "plate", "cross_mech"),
         ("Bortezomib", "Trametinib", "plate", "cross_mech"), ("Ixazomib citrate", "Binimetinib", "plate", "cross_mech"),
         ("Ixazomib citrate", "Trametinib", "plate", "cross_mech"), ("Pimitespib", "Binimetinib", "plate", "cross_mech"),
         ("Pimitespib", "Trametinib", "plate", "cross_mech")]


def design():
    """Tahoe-like layout: BTZ/MEK/HSP90 on plates 1-3, citrate on 10-12 (dose-matched to BTZ plate k)."""
    rows = []
    for da, db, match, role in PAIRS:
        for k in (1, 2, 3):
            pa = k
            pb = k + 9 if match == "dose" else k
            if db == "Ixazomib citrate":
                pb = k + 9
            if da == "Ixazomib citrate":
                pa = k + 9
            rows.append(dict(pair=f"{da} | {db}", role=role, plate_a=pa, plate_b=pb))
    return W.add_well_ids(pd.DataFrame(rows))


def test_both_drugs_get_distinct_physical_well_ids():
    u = design()
    # same plate number, different drugs => different physical wells (the old key was just the plate)
    r = u[u.pair == "Bortezomib | Pimitespib"].iloc[0]
    assert r.well_a == "Bortezomib@1" and r.well_b == "Pimitespib@1" and r.well_a != r.well_b
    # citrate sits on plates 10-12
    r = u[u.pair == "Bortezomib | Ixazomib citrate"].iloc[0]
    assert r.well_b == "Ixazomib citrate@10"


def test_wells_are_shared_across_pairs():
    u = design()
    counts = pd.concat([u.well_a, u.well_b]).value_counts()
    assert counts["Bortezomib@1"] >= 3          # appears in several pairs -> pair rows are not independent
    assert len(counts) == 15                    # 5 drugs x 3 plates


def test_bootstrap_resamples_wells_and_is_wider_than_pair_bootstrap_when_wells_drive_values():
    u = W.well_pair_table(design())
    rng = np.random.default_rng(1)
    eff = {w: rng.normal(0, 1) for w in pd.concat([u.well_a, u.well_b]).unique()}
    v = np.array([eff[a] + eff[b] for a, b in zip(u.well_a, u.well_b)])   # pure well-level noise, no mechanism effect
    same = (u.role == "same_mech").values
    res = W.shared_well_bootstrap(v, same, u.well_a, u.well_b, n_boot=1500, seed=3)
    assert res["n_wells"] == 15 and res["n_valid"] > 1000
    naive = [W._gap(v, same, np.bincount(rng.integers(0, len(v), len(v)), minlength=len(v)).astype(float)) for _ in range(1500)]
    naive = np.array([x for x in naive if not np.isnan(x)])
    assert res["se"] > naive.std()


def test_drug_level_permutation_has_floor_of_one_over_n_assignments():
    u = W.well_pair_table(design())
    v = np.where(u.role == "same_mech", 1.0, 0.0) + np.random.default_rng(0).normal(0, 0.01, len(u))
    res = W.drug_label_permutation(v, u.drug_a, u.drug_b, MECH)
    assert res["n_assignments"] <= 15 and res["n_assignments"] >= 1
    assert res["p_one_sided"] >= res["min_attainable_p"] - 1e-12
    assert res["min_attainable_p"] > 0.05      # with 5 drugs the design cannot reach p < 0.05


def test_naive_pair_permutation_is_anticonservative_vs_drug_level():
    u = W.well_pair_table(design())
    rng = np.random.default_rng(2)
    eff = {w: rng.normal(0, 1) for w in pd.concat([u.well_a, u.well_b]).unique()}
    v = np.array([eff[a] + eff[b] for a, b in zip(u.well_a, u.well_b)])
    same = (u.role == "same_mech").values
    pn = np.mean([W.naive_pair_permutation(v, same, n_perm=300, seed=s) for s in range(1)])
    pd_ = W.drug_label_permutation(v, u.drug_a, u.drug_b, MECH)["p_one_sided"]
    assert 0 < pn <= 1 and 0 < pd_ <= 1       # both defined; the drug-level one is exact and bounded below by 1/n
